"""Cost model: compile every release plan once and store its steps (CPU), for the evaluation.

    PYTHONPATH=src .venv/bin/python experiments/cm_plans.py [--jobs 8] [--out results/raw/cm/plans] [--seeded]

For each circuit of `results/p3_networks.csv` (status `pass`), each plan and each mode, compiles the plan with
`qctn.execute.compile_plan` and writes `<out>/<circuit>.pkl`: a list of rows with the plan's size and, per array
library, its steps as (`unique`: list of `qctn.cost.steps.Step`, `index`: position in `unique` of each step in
execution order). Dense plans have the same steps on both libraries; hyperindex ones differ in memory layout.

RQC networks draw their single-qubit gates at random and the full run didn't record the draw (see
`src/notes/deviations.md`, Phase 4 full run), so the hyperindex steps of an RQC plan here are not the ones the full
run timed. `--seeded` builds them with `cm_steps.rqc_seed`, the draw `cm_steps.py` and `cm_time.py` use.
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
MODES = ("hyper", "dense")


def pack(steps) -> tuple[list, np.ndarray]:
    uniq: dict = {}
    idx = np.fromiter((uniq.setdefault(s, len(uniq)) for s in steps), dtype=np.int32, count=len(steps))
    return list(uniq), idx


def compile_circuit(circuit: str, rows: list[dict], seeded: bool) -> list[dict]:
    import cm_steps
    import p4full_timing as T
    from qctn.cost.steps import program_steps
    from qctn.execute import compile_plan
    from qctn.paths import authors_plans
    from qctn.plans.authors import read_plan

    nets = (cm_steps.networks if seeded else T.networks)(circuit, [r["source"] for r in rows])
    out = []
    for r in sorted(rows, key=lambda r: r["plan"]):
        plan = read_plan(authors_plans() / f"resultats_{r['plan']}.txt")
        _, tn, arrays = nets[r["source"]]
        for mode in MODES:
            row = dict(plan=r["plan"], circuit=circuit, generator=r["generator"], source=r["source"], mode=mode)
            try:
                prog = compile_plan(tn, plan, hyper=(mode == "hyper"), arrays=arrays)
            except ValueError as e:
                out.append(dict(row, error=str(e)))
                continue
            row.update(ops=len(prog.ops), flops=prog.flops, log2_flops=math.log2(prog.flops) if prog.flops else 0.0,
                       peak_gb=prog.peak_bytes(8) / 2**30, max_rank=max(prog.reduced_ranks, default=0))
            if mode == "dense":
                packed = pack(program_steps(prog, "numpy"))
                row["steps"] = dict(numpy=packed, cupy=packed)
            else:
                row["steps"] = {lib: pack(program_steps(prog, lib)) for lib in ("numpy", "cupy")}
            out.append(row)
    return out


def _quiet():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def one(circuit, rows, seeded, out):
    dest = Path(out) / f"{circuit}.pkl"
    if dest.exists():
        return circuit, 0.0
    t0 = time.time()
    res = compile_circuit(circuit, rows, seeded)
    with open(dest.with_suffix(".part"), "wb") as f:
        pickle.dump(res, f)
    dest.with_suffix(".part").rename(dest)
    return circuit, time.time() - t0


def load(out: Path | str = ROOT / "results" / "raw" / "cm" / "plans") -> list[dict]:
    rows = []
    for p in sorted(Path(out).glob("*.pkl")):
        with open(p, "rb") as f:
            rows += pickle.load(f)
    return rows


def main(argv=None):
    import p4full_timing as T

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "raw" / "cm" / "plans"))
    ap.add_argument("--seeded", action="store_true")
    ap.add_argument("--circuits", default="")
    a = ap.parse_args(argv)
    _quiet()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    plans = T.plan_table()
    plans = plans[plans.status == "pass"]
    groups = {c: g.to_dict("records") for c, g in plans.groupby("circuit")}
    if a.circuits:
        groups = {c: groups[c] for c in a.circuits.split(",")}
    with ProcessPoolExecutor(a.jobs, initializer=_quiet) as ex:
        futs = [ex.submit(one, c, g, a.seeded, a.out) for c, g in groups.items()]
        for i, f in enumerate(as_completed(futs)):
            c, s = f.result()
            print(f"{i + 1}/{len(futs)} {c} {s:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
