"""Larger circuits: probes on a GPU. Is the predicted run time right beyond the calibration grid, and what fits?

    # GPU (scripts/slurm/bl_run.sbatch, --gres=gpu:1): MinFill plans only, a few repeats each
    PYTHONPATH=src .venv/bin/python experiments/bl_probe.py run --circuits QFT_29,RQC_3_8_52 --out results/raw/bl/probe1
    # afterwards, CPU
    PYTHONPATH=src .venv/bin/python experiments/bl_probe.py collect --raw results/raw/bl/probe1 [more]

`run`, in one process on one GPU (it refuses a GPU another process is using):

1. with `--calibrate`, a quick calibration of this GPU in this session (`qctn.cost`, about 30 s), so that a
   prediction can be compared with timings of the same session as well as with the stored calibrations;
2. per circuit, in the order given: build the network, make the MinFill plan, compile it in hyperindex form,
   predict (`bl_core.plan_size`), then
   - time it with the benchmark's timer (`qctn.execute.time_program`: complex64, 1 warm-up, every repeat kept),
     with as many repeats as fit in `--cap` seconds of measured time, at least `--min-repeats`, at most 50
     (`bl_core.repeats_for`);
   - if it ran: one more run with a device synchronisation after every step, which gives each step's own time
     (host and device together) next to the model's, and afterwards the size of CuPy's memory pool, which is
     the most device memory the run held at once (the pool keeps what it has allocated until it is emptied).

A plan that runs out of memory is recorded as such; that is one of the things the probes are for.
Output: `<out>/<circuit>.json` per circuit and `<out>/session_<job>.json`.

`collect` writes `results/bl_probes.csv` (one row per probe) and `results/bl_probe_steps.csv` (the steps
beyond the calibration grid, and per probe the sum of the others).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402

GB = 2**30


def profile(program, arrays, xp, mods: dict) -> dict:
    """One run with a synchronisation after every step. Per step: measured seconds (call + wait for the
    device), and the model's host + device seconds. Also the memory pool's size after the run."""
    from qctn.cost.steps import program_steps
    from qctn.cost.terms import path
    from qctn.execute.executor import prepare

    pool = xp.get_default_memory_pool()
    pool.free_all_blocks()
    leaves = prepare(program, arrays, xp, np.complex64)
    dev = xp.cuda.Device()
    slots = list(leaves) + [None] * len(program.ops)
    n = len(leaves)
    t = np.zeros(len(program.ops))
    pc = time.perf_counter
    dev.synchronize()
    for k, op in enumerate(program.ops):
        t0 = pc()
        slots[op.c] = xp.einsum(op.eq, slots[op.a], slots[op.b])
        dev.synchronize()
        t[k] = pc() - t0
        if op.a >= n:
            slots[op.a] = None
        if op.b >= n:
            slots[op.b] = None
    pool_bytes = pool.total_bytes()
    del slots, leaves
    pool.free_all_blocks()
    st = program_steps(program, "cupy")
    big = np.array([max(s.size(s.a), s.size(s.b), s.size(s.c)) > B.GRID_MAX_ELEMENTS or s.flops > B.GRID_MAX_FLOPS
                    for s in st], bool)
    out = dict(pool_gb=pool_bytes / GB, total_s=float(t.sum()), big_s=float(t[big].sum()),
               small_s=float(t[~big].sum()), n_big=int(big.sum()), steps=[])
    pred = {name: m.predict_steps(st) for name, m in mods.items()}
    for name, p in pred.items():
        hw = p.host + p.device
        out[f"pred_{name}_big_s"] = float(hw[big].sum())
        out[f"pred_{name}_small_s"] = float(hw[~big].sum())
    for k in np.flatnonzero(big):
        s = st[k]
        terms = {name: {key: h + w for key, (h, w) in m.step_terms(s).items()} for name, m in mods.items()}
        out["steps"].append(dict(
            step=int(k), route=path(s, "cupy"), eq=program.ops[k].eq, log2_flops=math.log2(s.flops),
            log2_a=math.log2(s.size(s.a)), log2_b=math.log2(s.size(s.b)), log2_c=math.log2(s.size(s.c)),
            measured_s=float(t[k]),
            **{f"pred_{name}_s": float(p.host[k] + p.device[k]) for name, p in pred.items()},
            **{f"terms_{name}": {key: v for key, v in sorted(tm.items(), key=lambda kv: -kv[1])[:4]}
               for name, tm in terms.items()}))
    return out


def probe(name: str, a, xp, mods: dict) -> dict:
    from qctn.bench.provenance import device_state
    from qctn.cost.steps import program_steps
    from qctn.execute import compile_plan, time_program
    from qctn.plans.generators import generate

    t0 = time.time()
    c, circ, tn, arrays = B.network(name)
    g = generate(tn, "mf")
    row = dict(circuit=name, family=c.family, source=c.label(), qubits=circ.n_qubits, tensors=len(tn.tensors),
               mf_s=round(g.elapsed, 4), state_before=device_state())
    size = B.plan_size(tn, g.steps, arrays, mods)
    row["size"] = size
    if "error" in size:
        row["status"] = f"skipped: {size['error']}"
        return row
    prog = compile_plan(tn, g.steps, hyper=True, arrays=arrays)
    st = program_steps(prog, "cupy")
    row["pred"] = {k: m.predict_steps(st).seconds for k, m in mods.items()}
    n = B.repeats_for(row["pred"]["a"], a.cap, a.min_repeats)
    row["repeats_asked"] = n
    # the budget only guards against a plan much slower than predicted: the repeat count already holds the cap
    budget = max(a.cap, 1.5 * n * row["pred"]["a"])
    tm = time_program(prog, arrays, backend="cupy", warmup=1, repeats=n, budget=budget, max_warmup=a.max_run)
    row.update(status=tm.status, times=[round(t, 6) for t in tm.times], wall=[round(t, 6) for t in tm.wall],
               warmup=[round(t, 6) for t in tm.warmup],
               result=None if tm.result is None else [tm.result.real, tm.result.imag])
    if tm.status in ("ok", "budget") and tm.times and not a.no_profile:
        try:
            row["profile"] = profile(prog, arrays, xp, mods)
        except Exception as e:  # noqa: BLE001
            row["profile_error"] = f"{type(e).__name__}: {e}"[:200]
            xp.get_default_memory_pool().free_all_blocks()
    row["state_after"] = device_state()
    row["seconds"] = round(time.time() - t0, 1)
    return row


def run(a) -> None:
    import cupy as xp

    from qctn.bench.provenance import device, device_state, library_versions, node_name

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from p4full_timing import node_snapshot

    state0 = device_state()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID") or f"local{os.getpid()}"
    node = node_name()
    info = dict(job=job, node=node, device=device("cupy"), versions=library_versions("cupy"), args=vars(a),
                state_start=state0, start=node_snapshot(node), probes=[])
    sfile = out / f"session_{job}.json"
    sfile.write_text(json.dumps(info, indent=1))
    if state0.get("others") and not a.allow_shared:
        sys.exit(f"{node}: {state0['others']} other process(es) on the GPU; not timing here")
    mods = B.models()
    t0 = time.time()
    if a.calibrate:
        from qctn.cost import calibration as C
        from qctn.cost.__main__ import QUICK

        m = C.measure("cupy", progress=lambda s: print(s, flush=True), **QUICK)
        model = C.fit(m)
        cal = out / f"cal_{job}.json"
        model.save(cal)
        mods["here"] = model
        info["calibration"] = dict(file=cal.name, seconds=m["seconds"])
        print(f"{time.strftime('%H:%M:%S')} quick calibration: {m['seconds']} s", flush=True)
    for name in a.circuits.split(","):
        if (out / f"{name}.json").exists():
            continue
        row = probe(name, a, xp, mods)
        row.update(job=job, node=node, gpu_index=info["device"]["index"])
        (out / f"{name}.json").write_text(json.dumps(row, indent=1))
        info["probes"].append(dict(circuit=name, status=row["status"], seconds=row.get("seconds")))
        sfile.write_text(json.dumps(info, indent=1))
        mean = float(np.mean(row["times"])) if row.get("times") else float("nan")
        pr = row.get("pred", {})
        print(f"{time.strftime('%H:%M:%S')} {name}: {row['status']}, {len(row.get('times', []))} repeats, mean "
              f"{mean:.4g} s, predicted " + ", ".join(f"{k} {v:.4g}" for k, v in pr.items())
              + f", pool {row.get('profile', {}).get('pool_gb', float('nan')):.3g} GB, counted "
              f"{row['size'].get('peak_gb', float('nan')):.3g} / {row['size'].get('peak_copy_gb', float('nan')):.3g} GB",
              flush=True)
    info.update(end=node_snapshot(node), seconds=round(time.time() - t0, 1), state_end=device_state())
    sfile.write_text(json.dumps(info, indent=1))
    print(f"session {job} on {node}: {len(info['probes'])} probes in {info['seconds']} s", flush=True)


def collect(a) -> None:
    rows, steps = [], []
    for raw in map(Path, a.raw):
        for f in sorted(raw.glob("*.json")):
            if f.name.startswith(("session_", "cal_")):
                continue
            r = json.loads(f.read_text())
            s, t, p = r["size"], np.array(r.get("times") or []), r.get("profile") or {}
            row = dict(circuit=r["circuit"], family=r["family"], qubits=r["qubits"], tensors=r["tensors"],
                       node=r["node"], gpu_index=r["gpu_index"], job=r["job"], status=r["status"],
                       log2_flops=s.get("log2_flops"), peak_gb=s.get("peak_gb"), peak_copy_gb=s.get("peak_copy_gb"),
                       pool_gb=p.get("pool_gb"), beyond_grid_share=s.get("beyond_grid_share"),
                       steps_beyond_grid=s.get("steps_beyond_grid"), top_terms=s.get("top_terms"),
                       n=len(t), mean_s=t.mean() if len(t) else None, median_s=np.median(t) if len(t) else None,
                       min_s=t.min() if len(t) else None, cv=(t.std(ddof=1) / t.mean()) if len(t) > 1 else None,
                       warmup_s=(r.get("warmup") or [None])[0])
            for k, v in (r.get("pred") or {}).items():
                row[f"pred_{k}_s"] = v
                row[f"ratio_{k}"] = (v / t.mean()) if len(t) else None
            for k in ("total_s", "big_s", "small_s", "n_big", "pred_a_big_s", "pred_a_small_s", "pred_here_big_s",
                      "pred_here_small_s"):
                row[f"profile_{k}"] = p.get(k)
            rows.append(row)
            for st in p.get("steps", []):
                steps.append(dict(circuit=r["circuit"], job=r["job"],
                                  **{k: v for k, v in st.items() if not k.startswith("terms_")},
                                  top_term=next(iter(st.get("terms_a", {})), None),
                                  terms_a="; ".join(f"{k} {v:.3g}" for k, v in st.get("terms_a", {}).items())))
    df = pd.DataFrame(rows).sort_values(["family", "log2_flops"])
    df.to_csv(a.out, index=False)
    pd.DataFrame(steps).to_csv(a.steps_out, index=False)
    cols = ["circuit", "node", "status", "n", "mean_s", "pred_a_s", "ratio_a", "ratio_here", "peak_copy_gb",
            "pool_gb"]
    print(df[[c for c in cols if c in df]].round(3).to_string())
    print(f"{len(df)} probes -> {a.out}; {len(steps)} steps beyond the grid -> {a.steps_out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--circuits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cap", type=float, default=30.0, help="measured seconds per plan")
    p.add_argument("--min-repeats", type=int, default=3)
    p.add_argument("--max-run", type=float, default=150.0, help="stop a plan whose warm-up run is over this")
    p.add_argument("--calibrate", action="store_true", help="a quick calibration of this GPU first")
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--allow-shared", action="store_true")
    p = sub.add_parser("collect")
    p.add_argument("--raw", nargs="+", required=True)
    p.add_argument("--out", default=str(B.RESULTS / "bl_probes.csv"))
    p.add_argument("--steps-out", default=str(B.RESULTS / "bl_probe_steps.csv"))
    a = ap.parse_args(argv)
    {"run": run, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
