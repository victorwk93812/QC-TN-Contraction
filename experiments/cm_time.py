"""Cost model: time the release plans of a sample of circuits on a backend, end to end (the evaluation's truth
where the full run has none: NumPy on a CPU, and RQC circuits in hyperindex form with a recorded gate draw).

    PYTHONPATH=src .venv/bin/python experiments/cm_time.py run --backend numpy --circuits GHZ_10,QFT_12 \
        --out results/raw/cm/time/<tag> [--modes hyper,dense] [--max-log2-flops 26] [--max-run 1.0] [--budget 5]
    PYTHONPATH=src .venv/bin/python experiments/cm_time.py sample --backend numpy   # prints a circuit list
    PYTHONPATH=src .venv/bin/python experiments/cm_time.py collect results/raw/cm/time/<tag> --name cpu

`run` follows the full run's protocol (`qctn.execute.time_program`: complex64, 1 warm-up + 50 runs, every run's
time kept), all plans of a circuit back to back, hyperindex mode then dense. A plan over `--max-log2-flops`
multiply-adds is skipped without running; one whose warm-up run is over `--max-run` seconds stops there
(`slow`); `--budget` caps a plan's measured seconds (`budget`, fewer repeats). RQC circuits are built with the
seed `cm_steps.rqc_seed` (the full run's draw wasn't recorded), so `cm_plans.py --seeded` compiles the same steps.
One file per circuit, `<out>/<circuit>.jsonl`, and `<out>/env_<job>.json`.

`sample` picks circuits for a backend: a spread over families among the circuits whose plans are all small enough
(by the full run's flop counts). `collect` writes `results/cm_time_<name>.csv`, one row per plan and mode.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
STATS = ("mean", "median", "min")


def run(a) -> None:
    import cm_steps
    import p4full_timing as T
    from qctn.execute import compile_plan, time_program
    from qctn.paths import authors_plans
    from qctn.plans.authors import read_plan

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = T.environment(a.backend)
    env["args"] = vars(a)
    env["threads"] = {v: __import__("os").environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    (out / f"env_{env['slurm_job'] or 'local'}.json").write_text(json.dumps(env, indent=1))
    print(json.dumps(env), flush=True)
    plans = T.plan_table()
    t_all = time.time()
    for circuit in a.circuits.split(","):
        dest = out / f"{circuit}.jsonl"
        if dest.exists():
            continue
        if a.deadline is not None and time.time() - t_all > a.deadline:
            print(f"deadline: stopped before {circuit}", flush=True)
            break
        rows = plans[(plans.circuit == circuit) & (plans.status == "pass")].to_dict("records")
        nets = cm_steps.networks(circuit, [r["source"] for r in rows])
        with open(dest.with_suffix(".part"), "w") as f:
            for mode in a.modes.split(","):
                for r in sorted(rows, key=lambda r: r["plan"]):
                    _, tn, arrays = nets[r["source"]]
                    plan = read_plan(authors_plans() / f"resultats_{r['plan']}.txt")
                    row = dict(plan=r["plan"], circuit=circuit, generator=r["generator"], source=r["source"],
                               mode=mode, node=env["node"], job=env["slurm_job"], backend=a.backend)
                    try:
                        prog = compile_plan(tn, plan, hyper=(mode == "hyper"), arrays=arrays)
                    except ValueError as e:
                        f.write(json.dumps(dict(row, status=f"skipped: compile: {e}")) + "\n")
                        continue
                    lf = math.log2(prog.flops) if prog.flops else 0.0
                    row.update(ops=len(prog.ops), log2_flops=lf, peak_gb=prog.peak_bytes(8) / 2**30)
                    if lf > a.max_log2_flops or row["peak_gb"] > a.max_gb:
                        row["status"] = "skipped: size"
                    else:
                        tm = time_program(prog, arrays, backend=a.backend, warmup=1, repeats=a.repeats,
                                          budget=a.budget, max_warmup=a.max_run)
                        row.update(status=tm.status, times=tm.times, warmup=tm.warmup)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    t = np.mean(row["times"]) if row.get("times") else float("nan")
                    print(f"{time.strftime('%H:%M:%S')} {r['plan']} {mode}: {row['status']} mean={t:.4g}s", flush=True)
        dest.with_suffix(".part").rename(dest)
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


def sample(a) -> None:
    """Circuits whose timed plans all have at most `--max-log2-flops` multiply-adds in both modes (full run's
    counts), spread over families: up to `--per-family` per family, evenly spaced in size."""
    t = pd.read_csv(ROOT / "results" / "p4full_timing.csv")
    t = t[t.status == "ok"]
    g = t.groupby("circuit").agg(family=("family", "first"), lf=("log2_flops", "max"), ops=("ops", "max"),
                                 plans=("plan", "nunique"), modes=("mode", "nunique"))
    g = g[(g.lf <= a.max_log2_flops) & (g.plans >= a.min_plans) & (g.modes == 2)]
    pick = []
    for _, h in g.groupby("family"):
        h = h.sort_values("ops")
        idx = sorted(set(np.linspace(0, len(h) - 1, min(a.per_family, len(h))).round().astype(int)))
        pick += list(h.index[idx])
    print(",".join(pick))
    print(f"{len(pick)} circuits, {int(g.loc[pick].plans.sum())} plans", file=sys.stderr)


def collect(a) -> None:
    rows = []
    for p in sorted(Path(a.run).glob("*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            t = np.asarray(r.pop("times", None) or [], float)
            w = r.pop("warmup", None) or []
            r.update(n=len(t), warmup_s=w[0] if w else np.nan,
                     **{s: (getattr(np, s)(t) if len(t) else np.nan) for s in STATS},
                     cv=(t.std(ddof=1) / t.mean()) if len(t) > 1 else np.nan)
            rows.append(r)
    df = pd.DataFrame(rows)
    dest = ROOT / "results" / f"cm_time_{a.name}.csv"
    df.to_csv(dest, index=False)
    print(df.groupby(["mode", "status"]).size().to_string())
    print(dest)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--backend", default="numpy")
    p.add_argument("--circuits", required=True)
    p.add_argument("--modes", default="hyper,dense")
    p.add_argument("--out", required=True)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--max-log2-flops", type=float, default=26.0)
    p.add_argument("--max-gb", type=float, default=8.0)
    p.add_argument("--max-run", type=float, default=2.0, help="a warm-up run over this many seconds stops the plan")
    p.add_argument("--budget", type=float, default=20.0, help="measured seconds per plan")
    p.add_argument("--deadline", type=float, default=None, help="no new circuit after this many seconds")
    p = sub.add_parser("sample")
    p.add_argument("--max-log2-flops", type=float, default=26.0)
    p.add_argument("--per-family", type=int, default=4)
    p.add_argument("--min-plans", type=int, default=3)
    p = sub.add_parser("collect")
    p.add_argument("run")
    p.add_argument("--name", required=True)
    a = ap.parse_args(argv)
    {"run": run, "sample": sample, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
