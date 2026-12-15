"""Larger circuits: shared helpers of the `bl_*` experiments (no GPU needed).

- `network(name)`: the catalog's first candidate for a circuit name, built (`qctn.catalog.candidates`). Larger
  instances of the generated families need no new catalog entry: `RQC_<rows>_<cols>_<depth>`, `QFT_<n>`,
  `QFT_IQFT_<n>` and `GHZ_<n>` are patterns there, and a QASM family resolves any size whose file the release
  has.
- `plan_size(tn, steps, arrays, models)`: what a plan costs in hyperindex form: ops, flops, the executor's
  count of live tensors, the same with the operand copies CuPy's `einsum` makes, predicted seconds per
  calibration, and how much of the prediction lies beyond the calibration grid.
- `repeats_for(seconds, ...)`: the repeat rule for long contractions.
"""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ITEMSIZE = 8  # complex64
CALIBRATIONS = {"a": RESULTS / "cm_cal_v100_a.json", "b": RESULTS / "cm_cal_v100_b.json"}
# The calibration grid's largest step (src/notes/ext-cost-model.md): arrays of 2^26 elements, 2^36 multiply-adds.
GRID_MAX_ELEMENTS = 1 << 26
GRID_MAX_FLOPS = 1 << 36
CARD_GB = 15.8  # Tesla V100-SXM2-16GB, as CuPy reports it
# What fits, by the count with copies (`step_memory`). From the probes and the open benchmark: the 30 probed
# MinFill plans up to 13.02 GB ran, the 10 from 13.65 GB up ran out of memory. A run holds more than the count:
# CuPy's pool had 1.0 to 1.5 times as much after a run (at most 14.9 GB). Between 13.02 and 13.65 nothing was run.
FIT_GB = 13.0


def models() -> dict:
    from qctn import cost

    return {k: cost.load(p) for k, p in CALIBRATIONS.items()}


def network(name: str):
    """(candidate, circuit, network, leaf arrays) of a circuit name. `<name>[seed=k]` is the same circuit with
    another seed for its random gate draws (RQC), as `qctn.catalog.Candidate.label` writes it."""
    import re

    from qctn.catalog import candidates
    from qctn.execute import leaf_arrays
    from qctn.tn import build

    m = re.fullmatch(r"(.*)\[seed=(\d+)\]", name)
    cands = candidates(m[1], seed=int(m[2])) if m else candidates(name)
    if not cands:
        raise KeyError(f"{name}: not a catalog name")
    c = cands[0]
    circ = c.build()
    tn = build(circ)
    return c, circ, tn, leaf_arrays(circ, tn)


def network_of(row) -> tuple:
    """`network(row["circuit"])`, with the catalog's label checked against the row's `source`."""
    c, circ, tn, arrays = network(row["circuit"])
    if c.label() != row["source"]:
        raise RuntimeError(f"{row['circuit']}: catalog gives {c.label()!r}, the table says {row['source']!r}")
    return c, circ, tn, arrays


def step_memory(program, steps) -> tuple[int, int, int]:
    """(peak, peak with copies, step of the latter) in elements.

    `peak` is the executor's count (`Program.peak_elements`): the live tensors while a step runs, its result
    included. CuPy's `einsum` first gathers an operand whose axis groups aren't adjacent and in order in memory
    into a new array (`copy:el` of `qctn.cost.terms`), which lives next to the operand until the product is
    done. `peak with copies` adds those elements to the step that makes them."""
    from qctn.cost.terms import terms

    size = {i: math.prod(s) for i, s in enumerate(program.leaf_shapes)}
    live = sum(size.values())
    peak = with_copies = live
    at = -1
    cache: dict = {}
    for k, (op, st) in enumerate(zip(program.ops, steps)):
        n = math.prod(op.out_shape)
        if st not in cache:
            cache[st] = int(terms(st, "cupy").get("copy:el", 0))
        during = live + n
        peak = max(peak, during)
        if during + cache[st] > with_copies:
            with_copies, at = during + cache[st], k
        live = during - size.pop(op.a) - size.pop(op.b)
        size[op.c] = n
    return peak, with_copies, at


def plan_size(tn, steps, arrays, mods: dict) -> dict:
    """Size and predicted run time of a plan in hyperindex form, or `error` if it doesn't compile (a step with
    more than 52 einsum labels)."""
    from qctn.execute import compile_plan

    try:
        p = compile_plan(tn, steps, hyper=True, arrays=arrays)
    except ValueError as e:
        return dict(error=str(e).split(": ")[-1])
    return program_size(p, mods)


def program_size(p, mods: dict) -> dict:
    """`plan_size` for a plan that is compiled already (`qctn.execute.Program`, hyperindex form)."""
    from qctn.cost.steps import program_steps

    st = program_steps(p, "cupy")
    peak, peak_c, _ = step_memory(p, st)
    assert peak == p.peak_elements, (peak, p.peak_elements)
    out = dict(ops=len(p.ops), log2_flops=math.log2(p.flops) if p.flops > 0 else None,
               max_rank=max(p.reduced_ranks, default=0), log2_max_el=math.log2(max(p.max_elements, 1)),
               peak_gb=peak * ITEMSIZE / 2**30, peak_copy_gb=peak_c * ITEMSIZE / 2**30,
               log2_max_step_flops=math.log2(max((s.flops for s in st), default=1)))
    big = [max(s.size(s.a), s.size(s.b), s.size(s.c)) > GRID_MAX_ELEMENTS or s.flops > GRID_MAX_FLOPS for s in st]
    out["steps_beyond_grid"] = int(sum(big))
    for name, m in mods.items():
        pr = m.predict_steps(st)
        out[f"pred_{name}_s"] = pr.seconds
        if name == "a":
            contrib = pr.contributions
            out["host_s"] = float(pr.host.sum())
            out["device_s"] = float(pr.device.sum())
            out["beyond_grid_share"] = (float(sum(c for c, b in zip(contrib, big) if b) / pr.seconds)
                                        if pr.seconds else 0.0)
            tot: dict[str, float] = {}
            for s in st:
                for k, (h, w) in m.step_terms(s).items():
                    tot[k] = tot.get(k, 0.0) + h + w
            top = sorted(tot.items(), key=lambda kv: -kv[1])[:3]
            add = sum(tot.values()) or 1.0
            out["top_terms"] = "; ".join(f"{k} {v / add:.0%}" for k, v in top)
    return out


def fit_class(size: dict, limit_gb: float) -> str:
    """`fits`, `memory` (over the limit, by the count with copies) or `labels` (doesn't compile)."""
    if "error" in size:
        return "labels"
    return "fits" if size["peak_copy_gb"] <= limit_gb else "memory"


def repeats_for(seconds: float, cap_s: float, lo: int = 5, hi: int = 50) -> int:
    """Measured repeats of a plan that takes `seconds` per run: as many as fit in `cap_s` seconds of measured
    time, at least `lo`, at most `hi` (the standard protocol's 50)."""
    if not seconds > 0:
        return hi
    return int(max(lo, min(hi, math.floor(cap_s / seconds))))
