"""The cost model: predicted run time of a compiled plan, in seconds, from a calibration.

A step has a *host* time h (until the call returns; on a GPU backend, the time to issue the work) and a *device*
time w (what the device still has to do when the call returns; zero on a CPU backend). Each is a sum over the
step's terms (`qctn.cost.terms`) of amount x price, the prices coming from a calibration.

A plan's steps run as a two-stage pipeline: the host issues step k when it is done issuing the steps before it,
and the device executes the steps in order as soon as it has them. With H_k = h_1 + ... + h_k, the device
finishes step k at

    F_k = max(F_{k-1}, H_k) + w_k,        F_0 = 0,

and the predicted run time is F_n = max_k (H_k + w_k + ... + w_n). When the device keeps up (small steps) this is
the sum of the host times plus the last tail; when it doesn't (large steps) it is the sum of the device times
plus the host time before the first large step. On a CPU backend w = 0 and the prediction is the sum of the
steps' times. `additive` is the upper bound sum(h + w), which doesn't need the order of the steps.

One host term depends on the step before (`after_blas`, CuPy only: see `qctn.cost.terms.ends_with_blas`); it is
added in `CostModel.sequence`, not in `step_cost`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qctn.cost.steps import LIBRARIES, Step, make_step, program_steps
from qctn.cost.terms import ends_with_blas, path, terms

FORMAT = "qctn.cost calibration 1"


@dataclass
class Prediction:
    """Per-step predictions for one plan, in execution order (seconds)."""
    host: np.ndarray  # h_k
    device: np.ndarray  # w_k
    finish: np.ndarray  # F_k

    @property
    def seconds(self) -> float:
        return float(self.finish[-1]) if len(self.finish) else 0.0

    @property
    def additive(self) -> float:
        return float(self.host.sum() + self.device.sum())

    @property
    def contributions(self) -> np.ndarray:
        """What each step adds to the run time: F_k - F_{k-1}. Sums to `seconds`."""
        return np.diff(self.finish, prepend=0.0)


def pipeline(host, device) -> np.ndarray:
    """F_k for host times h_k and device times w_k."""
    host, device = np.asarray(host, float), np.asarray(device, float)
    if not device.any():
        return np.cumsum(host)
    # F_k = max_j<=k (H_j + W_j..k) = W_1..k + max_j<=k (H_j - W_1..j-1)
    cw = np.cumsum(device)
    return cw + np.maximum.accumulate(np.cumsum(host) - (cw - device))


@dataclass
class CostModel:
    library: str  # whose routes the steps take: "numpy" or "cupy"
    host: dict[str, float]  # seconds per unit of each term
    device: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)  # environment, protocol and fit diagnostics of the calibration

    def __post_init__(self):
        if self.library not in LIBRARIES:
            raise ValueError(f"library must be one of {LIBRARIES}, not {self.library!r}")
        self._cache: dict[Step, tuple[float, float]] = {}

    # ---- one step -----------------------------------------------------------------------------------------
    def step_terms(self, step: Step) -> dict[str, tuple[float, float]]:
        """{term: (host seconds, device seconds)} for one step."""
        return {k: (v * self.host.get(k, 0.0), v * self.device.get(k, 0.0))
                for k, v in terms(step, self.library).items()}

    def step_cost(self, step: Step) -> tuple[float, float]:
        """(host, device) seconds for one step."""
        c = self._cache.get(step)
        if c is None:
            t = terms(step, self.library)
            c = (sum(v * self.host.get(k, 0.0) for k, v in t.items()),
                 sum(v * self.device.get(k, 0.0) for k, v in t.items()))
            self._cache[step] = c
        return c

    def pair_cost(self, a, b, dims: dict, *, kind: str = "tensordot", c=None) -> float:
        """Seconds (host + device) to contract a tensor with index labels `a` with one with labels `b`, both
        C-contiguous; `dims` maps a label to its dimension, `c` is the result's labels if not A's then B's
        unshared ones. An additive cost for a search over contraction trees: it leaves out what depends on the
        whole plan (memory layouts left by earlier steps, host and device overlapping, `after_blas`), so the sum
        over a tree is an upper bound of `predict` on a GPU backend when no operand arrives as a view."""
        return sum(self.step_cost(make_step(kind, a, b, dims, c=c)))

    # ---- a plan -------------------------------------------------------------------------------------------
    def sequence(self, unique, index) -> Prediction:
        """Per-step prediction for the plan whose k-th step is `unique[index[k]]`. This is where the one
        order-dependent host term is applied: `<route>:after_blas`, for a step of element-wise kernels that
        follows a step ending with a BLAS product (`qctn.cost.terms.ends_with_blas`)."""
        index = np.asarray(index, dtype=np.intp)
        hw = np.array([self.step_cost(s) for s in unique], float).reshape(-1, 2)
        host, device = hw[index, 0], hw[index, 1]
        if len(index) > 1 and any(k.endswith(":after_blas") for k in self.host):
            blas = np.array([ends_with_blas(s, self.library) for s in unique], bool)
            extra = np.array([0.0 if b else self.host.get(f"{path(s, self.library)}:after_blas", 0.0)
                              for s, b in zip(unique, blas)])
            host = host.copy()
            host[1:] += extra[index[1:]] * blas[index[:-1]]
        return Prediction(host, device, pipeline(host, device))

    def predict_steps(self, steps) -> Prediction:
        """Per-step prediction for a sequence of `Step`s in execution order."""
        unique: dict[Step, int] = {}
        index = [unique.setdefault(s, len(unique)) for s in steps]
        return self.sequence(list(unique), index)

    def steps(self, program) -> Prediction:
        """Per-step prediction for a `qctn.execute.Program` (from `compile_plan`)."""
        return self.predict_steps(program_steps(program, self.library))

    def predict(self, program) -> float:
        """Predicted run time of a compiled plan, in seconds."""
        return self.steps(program).seconds

    def breakdown(self, program) -> dict[str, float]:
        """Seconds per term over the whole plan (host + device, before the pipeline's overlap), largest first."""
        tot: dict[str, float] = {}
        steps = program_steps(program, self.library)
        for s in steps:
            for k, (h, w) in self.step_terms(s).items():
                tot[k] = tot.get(k, 0.0) + h + w
        for prev, s in zip(steps, steps[1:]):
            k = f"{path(s, self.library)}:after_blas"
            if k in self.host and ends_with_blas(prev, self.library) and not ends_with_blas(s, self.library):
                tot[k] = tot.get(k, 0.0) + self.host[k]
        return dict(sorted(tot.items(), key=lambda kv: -kv[1]))

    # ---- files --------------------------------------------------------------------------------------------
    def to_json(self) -> dict:
        return dict(format=FORMAT, library=self.library, host=self.host, device=self.device, **self.meta)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), indent=1) + "\n")

    @classmethod
    def from_json(cls, d: dict) -> "CostModel":
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT!r} file: format is {d.get('format')!r}")
        meta = {k: v for k, v in d.items() if k not in ("format", "library", "host", "device")}
        return cls(d["library"], dict(d["host"]), dict(d.get("device", {})), meta)


def load(calibration) -> CostModel:
    """A `CostModel` from a calibration file (path) or its parsed JSON (dict)."""
    if isinstance(calibration, dict):
        return CostModel.from_json(calibration)
    return CostModel.from_json(json.loads(Path(calibration).read_text()))
