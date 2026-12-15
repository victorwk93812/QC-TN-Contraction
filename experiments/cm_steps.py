"""Cost model: per-step timing of real plans, to see what a step's time depends on (not used for calibration).

    PYTHONPATH=src .venv/bin/python experiments/cm_steps.py profile --backend cupy --circuits GHZ_10,QFT_12 \
        --out results/raw/cm/steps/<tag> [--modes hyper,dense] [--reps 5] [--repeats 10]

For each plan of each circuit and each mode: compile, run once (warm-up), then

- time the whole plan end to end with `qctn.execute.time_program` (1 warm-up + `--repeats` runs), and
- run it `--reps` times with a device synchronisation after every step, recording per step the time until the
  call returned (host) and until the device was idle (total). On NumPy the two are the same.

The steps' descriptions (`qctn.cost.steps.Step`), whether each operand and result had the memory layout
`program_steps` predicts, and the times go to `<out>/<circuit>.pkl`; the session's environment and the timing
harness's own overhead (an empty step) to `<out>/env_<job>.json`. RQC circuits are built with a recorded seed
(`rqc_seed`), unlike the full run, so the hyperindex form is reproducible.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


def rqc_seed(circuit: str) -> int:
    return zlib.crc32(circuit.encode())


def networks(circuit: str, sources) -> dict:
    """Like `p4full_timing.networks`, with RQC gate draws seeded by the circuit's name."""
    import p4full_timing as T
    from qctn import builders as B
    from qctn.execute import leaf_arrays
    from qctn.tn import build

    out = {}
    for s in dict.fromkeys(sources):
        cand = T.candidate(circuit, s)
        if cand.family == "RQC":
            p = cand.params
            circ = B.rqc(p["rows"], p["cols"], p["depth"], final_h=p["final_h"], seed=rqc_seed(circuit))
        else:
            circ = cand.build()
        tn = build(circ)
        out[s] = (circ, tn, leaf_arrays(circ, tn))
    return out


def sync_fn(xp):
    if xp.__name__ == "cupy":
        return xp.cuda.Device().synchronize
    return lambda: None


def harness_overhead(xp, n: int = 2000) -> dict:
    """Seconds the per-step harness adds around an empty step: (host, total), median of `n`."""
    sync = sync_fn(xp)
    pc = time.perf_counter
    h, t = [], []
    for _ in range(n):
        sync()
        t0 = pc()
        t1 = pc()
        sync()
        t2 = pc()
        h.append(t1 - t0)
        t.append(t2 - t0)
    return dict(host=float(np.median(h)), total=float(np.median(t)))


def profile_program(program, leaves, xp, steps, reps: int):
    """(host, total) arrays of shape (reps, steps), and per step whether the layout prediction held."""
    from qctn.cost.steps import call, memory_order

    sync = sync_fn(xp)
    pc = time.perf_counter
    fns = [call(s, xp) for s in steps]
    n = len(program.ops)
    host = np.zeros((reps, n))
    tot = np.zeros((reps, n))
    layout_ok = np.ones(n, bool)
    nl = len(leaves)
    for r in range(reps):
        slots = list(leaves) + [None] * n
        for k, op in enumerate(program.ops):
            a, b = slots[op.a], slots[op.b]
            f = fns[k]
            sync()
            t0 = pc()
            out = f(a, b)
            t1 = pc()
            sync()
            t2 = pc()
            host[r, k] = t1 - t0
            tot[r, k] = t2 - t0
            if r == 0:
                s = steps[k]
                layout_ok[k] = (memory_order(a, s.a) == (s.a_mem or s.a)
                                and memory_order(b, s.b) == (s.b_mem or s.b))
            slots[op.c] = out
            if op.a >= nl:
                slots[op.a] = None
            if op.b >= nl:
                slots[op.b] = None
            del a, b, out
    return host, tot, layout_ok


def profile(a) -> None:
    import p4full_timing as T
    from qctn.cost.steps import program_steps
    from qctn.execute import compile_plan, time_program
    from qctn.execute.executor import get_backend, prepare, run
    from qctn.paths import authors_plans
    from qctn.plans.authors import read_plan

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    xp = get_backend(a.backend)
    env = T.environment(a.backend)
    env["harness"] = harness_overhead(xp)
    env["args"] = vars(a)
    tag = env["slurm_job"] or "local"
    (out / f"env_{tag}.json").write_text(json.dumps(env, indent=1))
    print(json.dumps(env), flush=True)
    plans = T.plan_table()
    inv = None
    if a.max_peak_gb is not None or a.max_pred is not None or a.max_log2_flops is not None:
        import pandas as pd

        inv = pd.read_csv(ROOT / "results" / "p4full_timing.csv").set_index(["plan", "mode"])
    for circuit in a.circuits.split(","):
        dest = out / f"{circuit}.pkl"
        if dest.exists():
            continue
        rows = plans[(plans.circuit == circuit) & (plans.status == "pass")].to_dict("records")
        nets = networks(circuit, [r["source"] for r in rows])
        res = []
        for mode in a.modes.split(","):
            for r in sorted(rows, key=lambda r: r["plan"]):
                if inv is not None:
                    q = inv.loc[(r["plan"], mode)]
                    if q.status != "ok" or (a.max_pred is not None and q["mean"] > a.max_pred) or (
                            a.max_peak_gb is not None and q.peak_gb > a.max_peak_gb) or (
                            a.max_log2_flops is not None and q.log2_flops > a.max_log2_flops):
                        continue
                _, tn, arrays = nets[r["source"]]
                plan = read_plan(authors_plans() / f"resultats_{r['plan']}.txt")
                prog = compile_plan(tn, plan, hyper=(mode == "hyper"), arrays=arrays)
                steps = program_steps(prog, a.backend)
                row = dict(plan=r["plan"], circuit=circuit, generator=r["generator"], source=r["source"], mode=mode,
                           ops=len(prog.ops), flops=prog.flops, peak_gb=prog.peak_bytes(8) / 2**30, steps=steps)
                try:
                    tm = time_program(prog, arrays, backend=a.backend, warmup=1, repeats=a.repeats)
                    row.update(status=tm.status, times=tm.times, wall=tm.wall, warmup=tm.warmup)
                    if tm.status == "ok":
                        leaves = prepare(prog, arrays, xp, np.complex64)
                        run(prog, leaves, xp)
                        host, tot, ok = profile_program(prog, leaves, xp, steps, a.reps)
                        row.update(host=host, total=tot, layout_ok=ok)
                        del leaves
                except Exception as e:  # noqa: BLE001 - recorded, the other plans go on
                    row["status"] = f"error: {type(e).__name__}: {e}"
                if a.backend == "cupy":
                    xp.get_default_memory_pool().free_all_blocks()
                res.append(row)
                t = np.mean(row["times"]) if row.get("times") else float("nan")
                ps = row["total"].min(0).sum() if "total" in row else float("nan")
                print(f"{time.strftime('%H:%M:%S')} {r['plan']} {mode}: {row['status']} e2e={t:.4g}s "
                      f"sum of steps={ps:.4g}s layout ok={row.get('layout_ok', np.array([])).mean():.3f}", flush=True)
        with open(dest.with_suffix(".part"), "wb") as f:
            pickle.dump(res, f)
        dest.with_suffix(".part").rename(dest)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--backend", default="cupy")
    p.add_argument("--circuits", required=True)
    p.add_argument("--modes", default="hyper,dense")
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=5, help="per-step passes")
    p.add_argument("--repeats", type=int, default=10, help="end-to-end runs")
    p.add_argument("--max-pred", type=float, default=None, help="skip plans whose full-run mean is over this (s)")
    p.add_argument("--max-peak-gb", type=float, default=None)
    p.add_argument("--max-log2-flops", type=float, default=None, help="skip plans over this (full run's count)")
    a = ap.parse_args(argv)
    {"profile": profile}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
