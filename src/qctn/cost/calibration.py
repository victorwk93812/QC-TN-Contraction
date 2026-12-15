"""Calibration: time synthetic single steps on the target backend and fit the prices of the cost model's terms.

Nothing here uses a circuit or a plan. `grid` builds a fixed, machine-independent list of synthetic steps;
`measure` times each of them on a backend; `fit` turns the measurements into a `CostModel`.

**Grid** (`grid(kind)`, for `tensordot` or `einsum`), split between families of steps (products without
contraction, contractions with and without batch labels, 0-d operands, inner products) so that every route a
library may take is covered:

- a *structure* sample: small steps (at most 2^12 multiply-adds) with random numbers of kept, contracted and (for
  `einsum`) batch labels, random axis orders and, for `einsum`, operands that are transposed views, as CuPy's and
  NumPy's `einsum` return them. Small steps cost the call's fixed overhead, which depends on the route taken
  and the number of axes, not on the size;
- a *size* lattice: log2 of the kept, contracted and batch sizes on a lattice up to `max_log2_el` elements per
  array and `max_log2_flops` multiply-adds, each point with operands that need no copy, one copy or two.

**Measurement** (`measure`), for each step, with operands made once and results released after each call. One
untimed call first (kernel compilation, memory pool), then one to size the number of repeats: at most `repeats`,
at least `min_repeats`, within `step_budget` seconds; a step whose single call is over `max_step` seconds is
skipped, so a slow backend calibrates on smaller steps.

- *host time*: device idle; start; call; the call returns. (The rest, until the device is idle again, is kept
  as the `tail`.) On a GPU backend, steps that issue only element-wise kernels are timed a second time with a
  small BLAS product issued (and synchronised) just before each call: inside a plan such a step often follows a
  matrix product, and CuPy's first element-wise kernel after a cuBLAS call takes longer to issue. The difference
  is the route's `after_blas` price.
- *device time* (GPU backends): how long the device is busy with the step. A step's kernels start while the
  call is still running, so the tail misses part of it. Instead a long fixed matrix product (the blocker) is
  queued, then n copies of the step while the device is still busy with it, and everything is synchronised: the
  total minus the blocker's own time, over n, is the step's device time. `device_repeats` such rounds.

On NumPy there is no device time and the host time is the whole step. The mean, median and minimum over the
repeats are kept per step in the measurement, so a fit can be redone without measuring again.

**Fit** (`fit`): host time and device time are each a non-negative combination of the step's terms
(`qctn.cost.terms`), fitted by non-negative least squares on relative error.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from qctn.cost.steps import KINDS, Step, call, instantiate, make_step
from qctn.cost.terms import ends_with_blas

SMALL_FLOPS = 1 << 12  # structure sample: steps up to this many multiply-adds
STATS = ("mean", "median", "min")
MEASUREMENT_FORMAT = "qctn.cost measurement 2"


# ---------------------------------------------------------------------------------------------- grid

def _merge(rng, groups, blocks: bool) -> list:
    """An axis order from groups of labels: the groups as blocks in a random order, or a random interleaving that
    keeps each group's own order (how the kept and contracted axes of an intermediate tensor lie)."""
    groups = [list(g) for g in groups if g]
    if blocks:
        return [x for i in rng.permutation(len(groups)) for x in groups[i]]
    tags = [i for i, g in enumerate(groups) for _ in g]
    its = [iter(g) for g in groups]
    return [next(its[tags[i]]) for i in rng.permutation(len(tags))]


def _view(rng, labels):
    """A memory order for an operand that is a transposed view: two or three blocks of its axis order exchanged
    (a library's result laid out group by group), or, one time in four, a random permutation."""
    n = len(labels)
    if n < 2:
        return None
    if rng.random() < 0.25:
        m = [labels[i] for i in rng.permutation(n)]
    else:
        cuts = sorted(rng.choice(np.arange(1, n), size=min(n - 1, int(rng.integers(1, 3))), replace=False))
        blocks = [list(x) for x in np.split(np.arange(n), cuts)]
        order = list(range(len(blocks)))[::-1] if len(blocks) == 2 else list(rng.permutation(len(blocks)))
        m = [labels[i] for j in order for i in blocks[j]]
    return m if m != list(labels) else None


def _synthetic(rng, kind, nbt, nk, ma, mb, layout, dims=None, views=0.0) -> Step:
    """A step with `nbt` batch, `nk` contracted, `ma` / `mb` kept labels. `layout` = (A's groups as blocks, B's
    groups as blocks, B has the shared labels in A's order); False means interleaved groups, and shared labels
    in a random order on B. `views`: probability that an operand is a transposed view (its memory order differs
    from its axis order)."""
    bt = [("t", i) for i in range(nbt)]
    k = [("k", i) for i in range(nk)]
    a_keep = [("a", i) for i in range(ma)]
    b_keep = [("b", i) for i in range(mb)]
    a = _merge(rng, [bt, k, a_keep], layout[0])
    same = layout[2]
    b = _merge(rng, [bt if same else [bt[i] for i in rng.permutation(nbt)],
                     k if same else [k[i] for i in rng.permutation(nk)], b_keep], layout[1])
    dims = dims or {}
    d = {x: dims.get(x, 2) for x in a + b}
    mem = [_view(rng, labels) if rng.random() < views else None for labels in (a, b)]
    # the executor's result order: A's surviving labels in A's order, then B's; a batch label sits where its
    # group's first surviving index is, on A's side or on B's
    late = {x for x in bt if rng.random() < 0.3}
    c = [x for x in a if x[0] == "a" or (x[0] == "t" and x not in late)] + [x for x in b if x[0] == "b" or x in late]
    return make_step(kind, a, b, d, mem[0], mem[1], c)


def grid(kind: str, *, seed: int = 0, n_structure: int = 200, max_log2_el: int = 26, max_log2_flops: int = 36,
         lattice=(0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), n_size: int = 300,
         small_flops: int = SMALL_FLOPS) -> list[Step]:
    """The synthetic steps for `kind`, small ones first. Deterministic for a seed."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    es = kind == "einsum"
    lat = [x for x in lattice if x <= max_log2_el]
    pos = [x for x in lat if x > 0]
    low = small_flops.bit_length() - 1
    r = range
    # family -> (share of the grid, small (batch, contracted, kept A, kept B) counts, lattice of the same)
    if es:
        families = {
            "product": (0.35, [(t, 0, a, b) for t in r(5) for a in r(6) for b in r(6) if t + a and t + b],
                        [(t, 0, a, b) for t in (0, 1, 2, 4, 8, 12, 16, 20) for a in lat for b in lat if t + a and t + b]),
            "contract": (0.26, [(0, k, a, b) for k in r(1, 5) for a in r(6) for b in r(6) if a + b],
                         [(0, k, a, b) for k in pos for a in lat for b in lat if a + b]),
            "batched": (0.28, [(t, k, a, b) for t in r(1, 4) for k in r(1, 5) for a in r(5) for b in r(5)],
                        [(t, k, a, b) for t in (1, 2, 4, 8, 12) for k in pos for a in lat for b in lat]),
            "inner": (0.05, [(0, k, 0, 0) for k in r(1, 9)], [(0, k, 0, 0) for k in pos]),
            "scalar": (0.06, [(0, 0, a, b) for a in r(9) for b in r(9) if (a == 0) != (b == 0)],
                       [(0, 0, a, b) for a in lat for b in lat if (a == 0) != (b == 0)]),
        }
    else:
        families = {
            "matrix": (0.80, [(0, k, a, b) for k in r(5) for a in r(6) for b in r(6) if a + b and k + a and k + b],
                       [(0, k, a, b) for k in lat for a in lat for b in lat if a + b and k + a and k + b]),
            "inner": (0.10, [(0, k, 0, 0) for k in r(1, 9)], [(0, k, 0, 0) for k in pos]),
            "scalar": (0.10, [(0, 0, a, b) for a in r(9) for b in r(9) if (a == 0) != (b == 0)],
                       [(0, 0, a, b) for a in lat for b in lat if (a == 0) != (b == 0)]),
        }
    out: dict[Step, None] = {}
    for share, small, big in families.values():
        # structure sample
        small = [p for p in small if sum(p) <= low]
        got, tries, want = 0, 0, round(share * n_structure)
        while got < want and tries < 50 * want:
            tries += 1
            nbt, nk, ma, mb = small[rng.integers(len(small))]
            labels = [(g, i) for g, n in (("t", nbt), ("k", nk), ("a", ma), ("b", mb)) for i in range(n)]
            dims = {x: 4 for x in labels if rng.random() < 0.12}
            lay = (rng.random() < 0.4, rng.random() < 0.4, rng.random() < 0.6)
            s = _synthetic(rng, kind, nbt, nk, ma, mb, lay, dims, views=0.35 if es else 0.0)
            if s.flops <= small_flops and s not in out:
                out[s] = None
                got += 1
        # size lattice: even coverage of the total size, by round-robin over log2 of the multiply-adds
        by: dict[int, list] = {}
        for i in rng.permutation(len(big)):
            nbt, nk, ma, mb = big[i]
            if (low < nbt + nk + ma + mb <= max_log2_flops
                    and max(nbt + nk + ma, nbt + nk + mb, nbt + ma + mb) <= max_log2_el):
                by.setdefault(nbt + nk + ma + mb, []).append(big[i])
        chosen, want = [], round(share * n_size)
        while len(chosen) < want and any(by.values()):
            for f in sorted(by):
                if by[f] and len(chosen) < want:
                    chosen.append(by[f].pop())
        for i, (nbt, nk, ma, mb) in enumerate(chosen):
            lay = [(True, True), (False, True), (True, False), (False, False)][i % 4] + (i % 8 < 5,)
            out.setdefault(_synthetic(rng, kind, nbt, nk, ma, mb, lay, views=0.2 if es else 0.0))
    return sorted(out, key=lambda s: (s.flops, s.size(s.a) + s.size(s.b)))


# ---------------------------------------------------------------------------------------------- measurement

def _sync(xp):
    if xp.__name__ == "cupy":
        return xp.cuda.Device().synchronize
    return lambda: None


def _stats(x) -> dict:
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), median=float(np.median(x)), min=float(x.min()))


def environment(backend: str) -> dict:
    """Backend, device and library versions for a calibration file."""
    env = dict(backend=backend, date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               python=platform.python_version(), numpy=np.__version__, machine=platform.machine(),
               node=os.environ.get("SLURMD_NODENAME"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               threads={v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
               cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                env["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        env["blas"] = f"{blas.get('name')} {blas.get('version')}"
    except Exception:  # noqa: BLE001 - informational only
        pass
    if backend == "cupy":
        import cupy

        p = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
        env.update(cupy=cupy.__version__, device=p["name"].decode(),
                   device_mem_gb=round(p["totalGlobalMem"] / 2**30, 1),
                   cuda_runtime=cupy.cuda.runtime.runtimeGetVersion(),
                   cuda_driver=cupy.cuda.runtime.driverGetVersion())
    else:
        env["device"] = env.get("cpu", platform.processor())
    return env


class _Blocker:
    """A fixed matrix product that keeps the device busy for a few milliseconds, and its own time."""

    def __init__(self, xp, sync, target: float = 4e-3, dtype="complex64"):
        self.xp, self.sync = xp, sync
        n = 512
        while True:
            self.x = xp.full((n, n), 0.5 + 0.25j, dtype=dtype)
            self.y = xp.full((n, n), 0.25 - 0.5j, dtype=dtype)
            self.z = xp.empty((n, n), dtype=dtype)
            self.run()
            sync()
            if self._once() >= target or n >= 8192:
                break
            n *= 2
        self.n = n
        self.refresh(20)

    def run(self):
        self.xp.matmul(self.x, self.y, out=self.z)

    def _once(self) -> float:
        self.sync()
        t0 = time.perf_counter()
        self.run()
        self.sync()
        return time.perf_counter() - t0

    def refresh(self, k: int = 5) -> float:
        self.seconds = float(np.median([self._once() for _ in range(k)]))
        return self.seconds


def measure(backend: str = "numpy", *, kinds=KINDS, steps: dict[str, list[Step]] | None = None,
            dtype="complex64", repeats: int = 50, min_repeats: int = 3, device_repeats: int = 8,
            step_budget: float = 0.3, max_step: float = 0.1, seed: int = 0, progress=None, **grid_options) -> dict:
    """Time the grid on `backend` ("numpy" or "cupy"). Returns the measurement: environment, protocol, and per
    step its description and the host / device statistics. `steps` replaces the grid (for tests)."""
    from qctn.execute.executor import get_backend

    xp = get_backend(backend)
    gpu = backend == "cupy"
    sync = _sync(xp)
    pc = time.perf_counter
    t_start = time.time()
    env = environment(backend)
    # the harness's own time around an empty step
    e_host, e_tail = [], []
    for _ in range(2000):
        sync()
        t0 = pc()
        t1 = pc()
        sync()
        t2 = pc()
        e_host.append(t1 - t0)
        e_tail.append(t2 - t1)
    empty = dict(host=float(np.median(e_host)), tail=float(np.median(e_tail)))
    blocker = _Blocker(xp, sync, dtype=dtype) if gpu else None
    if gpu:
        dx, dy, dz = xp.ones((4, 4), dtype), xp.ones((4, 4), dtype), xp.empty((4, 4), dtype)
        decoy = lambda: xp.matmul(dx, dy, out=dz)  # noqa: E731
        decoy()
    rows = []
    for kind in kinds:
        todo = steps[kind] if steps is not None else grid(kind, seed=seed, **grid_options)
        rate = np.inf  # fastest seconds per multiply-add seen on a large step of this kind
        for i, s in enumerate(todo):
            row = dict(kind=kind, step=step_to_json(s), status="ok")
            rows.append(row)
            t_step = time.time()
            if progress and i and i % 100 == 0:
                progress(f"{kind}: {i}/{len(todo)} steps, {time.time() - t_start:.0f} s")
            if np.isfinite(rate) and s.flops * rate > 4 * max_step:  # far over the limit even at the best rate
                row.update(status="skipped: slow", estimate=float(s.flops * rate), ran=False)
                continue
            try:
                if gpu:
                    # an empty pool for every step, as a plan finds it: with free blocks of other sizes left in
                    # it, CuPy's pool splits one for each temporary and merges it back when released, and a
                    # step with several temporaries (einsum's matmul route) issues some 10% slower
                    xp.get_default_memory_pool().free_all_blocks()
                a, b = instantiate(s, xp, dtype, seed=i)
                f = call(s, xp)
                sync()
                t0 = pc()
                out = f(a, b)  # first call: kernel compilation, memory pool
                sync()
                first = pc() - t0
                del out
                if first > 4 * max_step:
                    row.update(status="skipped: slow", estimate=first, ran=True)
                    continue
                t0 = pc()
                out = f(a, b)
                sync()
                est = pc() - t0
                del out
                if s.flops > 1 << 16:
                    rate = min(rate, est / s.flops)
                if est > max_step:
                    row.update(status="skipped: slow", estimate=est, ran=True)
                    continue
                n = int(min(repeats, max(min_repeats, step_budget / max(est, 1e-9))))
                host, tail = [], []
                for _ in range(n):
                    sync()
                    t0 = pc()
                    out = f(a, b)
                    t1 = pc()
                    sync()
                    t2 = pc()
                    del out
                    host.append(t1 - t0)
                    tail.append(t2 - t1)
                row.update(n=n, host=_stats(host), tail=_stats(tail))
                if gpu and not ends_with_blas(s, backend):
                    after = []  # the same with a small BLAS product issued just before
                    for _ in range(n):
                        decoy()
                        sync()
                        t0 = pc()
                        out = f(a, b)
                        t1 = pc()
                        sync()
                        del out
                        after.append(t1 - t0)
                    row["host_after_blas"] = _stats(after)
                if gpu:
                    if i % 25 == 0:
                        blocker.refresh()
                    tb = blocker.seconds
                    k = int(min(32, max(1, 0.5 * tb / max(float(np.mean(host)), 1e-6))))  # issued within the blocker
                    rounds = int(min(device_repeats, max(2, step_budget / (tb + k * est))))
                    dev, late = [], 0
                    for _ in range(rounds):
                        sync()
                        t0 = pc()
                        blocker.run()
                        for _ in range(k):
                            out = f(a, b)
                        t1 = pc()
                        sync()
                        t2 = pc()
                        del out
                        late += (t1 - t0) > tb  # the device went idle before the host was done: not saturated
                        dev.append((t2 - t0 - tb) / k)
                    row.update(device=_stats(dev), device_copies=k, device_rounds=rounds, device_late=int(late),
                               blocker=tb)
            except Exception as e:  # noqa: BLE001 - e.g. out of memory: recorded, the grid goes on
                row["status"] = f"error: {type(e).__name__}: {e}"
            finally:
                a = b = out = f = None
                if gpu and row["status"] != "ok":
                    xp.get_default_memory_pool().free_all_blocks()
                row["elapsed"] = round(time.time() - t_step, 4)
        if gpu:
            xp.get_default_memory_pool().free_all_blocks()
    return dict(format=MEASUREMENT_FORMAT, environment=env, dtype=str(np.dtype(dtype)),
                protocol=dict(repeats=repeats, min_repeats=min_repeats, device_repeats=device_repeats,
                              step_budget=step_budget, max_step=max_step, seed=seed, grid=grid_options,
                              empty=empty, blocker=None if blocker is None else dict(n=blocker.n, seconds=blocker.seconds)),
                seconds=round(time.time() - t_start, 1), steps=rows)


# ---------------------------------------------------------------------------------------------- fit

HOST_FLOOR = 1e-6  # seconds: relative errors are taken against at least this much
DEVICE_FLOOR = 2e-6


def targets(measurement: dict, stat: str = "mean"):
    """(steps, host seconds, device seconds) of the measured steps."""
    if stat not in STATS:
        raise ValueError(f"stat must be one of {STATS}, not {stat!r}")
    steps, host, dev = [], [], []
    for r in measurement["steps"]:
        if r["status"] != "ok":
            continue
        steps.append(step_from_json(r["step"]))
        host.append(r["host"][stat])
        dev.append(max(r["device"][stat], 0.0) if "device" in r else 0.0)
    return steps, np.array(host), np.array(dev)


def _nnls_relative(x: np.ndarray, y: np.ndarray, floor: float) -> np.ndarray:
    from scipy.optimize import nnls

    if not len(y) or not y.any():
        return np.zeros(x.shape[1])
    scale = x.max(0)
    scale[scale == 0] = 1.0
    w = 1.0 / np.maximum(y, floor)
    coef, _ = nnls((x / scale) * w[:, None], y * w, maxiter=200 * x.shape[1])
    return coef / scale


def fit(measurement: dict, *, stat: str = "mean", library: str | None = None, terms_fn=None):
    """A `CostModel` from a measurement: non-negative least squares on relative error, host and device apart."""
    from qctn.cost.model import CostModel
    from qctn.cost.terms import path, terms

    terms_fn = terms_fn or terms
    env = measurement["environment"]
    library = library or env["backend"]
    steps, host, dev = targets(measurement, stat)
    tm = [terms_fn(s, library) for s in steps]
    names = sorted({k for t in tm for k in t})
    x = np.array([[t.get(k, 0.0) for k in names] for t in tm], float).reshape(len(tm), len(names))
    th, tw = _nnls_relative(x, host, HOST_FLOOR), _nnls_relative(x, dev, DEVICE_FLOOR)
    paths = np.array([path(s, library) for s in steps])
    ph, pw = x @ th, x @ tw
    diag = {}
    for p in sorted(set(paths)):
        m = paths == p
        d = dict(steps=int(m.sum()),
                 host_median_abs_rel=float(np.median(np.abs(ph[m] - host[m]) / np.maximum(host[m], HOST_FLOOR))))
        big = m & (dev > 50e-6)
        if big.any():
            d.update(device_steps_over_50us=int(big.sum()),
                     device_median_abs_rel=float(np.median(np.abs(pw[big] - dev[big]) / dev[big])))
        diag[p] = d
    status: dict[str, int] = {}
    for r in measurement["steps"]:
        k = r["status"].split(":")[0]
        status[k] = status.get(k, 0) + 1
    meta = dict(environment=env, dtype=measurement["dtype"], protocol=measurement["protocol"], statistic=stat,
                calibration_seconds=measurement["seconds"], grid_steps=status, fit=diag)
    host_prices = {k: float(v) for k, v in zip(names, th) if v > 0}
    # the extra host time of an element-wise route right after a BLAS product: median over the route's steps
    extra: dict[str, list] = {}
    for r, p in zip((r for r in measurement["steps"] if r["status"] == "ok"), paths):
        if "host_after_blas" in r:
            extra.setdefault(p, []).append(r["host_after_blas"][stat] - r["host"][stat])
    for p, v in extra.items():
        if np.median(v) > 0:
            host_prices[f"{p}:after_blas"] = float(np.median(v))
    return CostModel(library, host_prices, {k: float(v) for k, v in zip(names, tw) if v > 0}, meta)


def calibrate(backend: str = "numpy", *, stat: str = "mean", progress=None, **measure_options):
    """Measure the grid on `backend` and fit: returns (CostModel, measurement)."""
    m = measure(backend, progress=progress, **measure_options)
    return fit(m, stat=stat), m


# ---------------------------------------------------------------------------------------------- files

def step_to_json(s: Step) -> list:
    return [s.kind, list(s.a), list(s.b), list(s.c), list(s.dims),
            None if s.a_mem is None else list(s.a_mem), None if s.b_mem is None else list(s.b_mem)]


def step_from_json(v) -> Step:
    kind, a, b, c, dims, am, bm = v
    return Step(kind, tuple(a), tuple(b), tuple(c), tuple(dims), None if am is None else tuple(am),
                None if bm is None else tuple(bm))


def save_measurement(m: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(m))


def load_measurement(path) -> dict:
    return json.loads(Path(path).read_text())
