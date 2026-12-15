"""Larger circuits, stage 2: time the plans, with the benchmark's block layout and the rule for long runs.

    # CPU, once: what will be timed, predicted GPU time, shards per session
    PYTHONPATH=src .venv/bin/python experiments/bl_time.py inventory [--shards 8] [--shards2 2]
    # GPU, one task per shard (scripts/slurm/bl_time.sbatch)
    PYTHONPATH=src .venv/bin/python experiments/bl_time.py run --session s1 --shard K --out results/raw/bl/time1
    # afterwards: the datasets' timing records and a table
    PYTHONPATH=src .venv/bin/python experiments/bl_time.py collect --raw results/raw/bl/time1

Input: the dataset of the seven generators' plans (`results/bench_large_v1`, written by `bl_generate.py collect
--dataset`), optionally further datasets whose plans join the same blocks (`--ext`, default the cotengra
extension's), and the plans' sizes (`results/bl_planning.csv`, `results/bl_ext_cotengra_planning.csv`).

As in the open benchmark (`experiments/bench_time.py`, `qctn.bench.protocol`): a circuit's plans run back to back
in one process on one GPU (a block), each distinct plan once, in a seeded random order, with the MinFill plan at
the start, in the middle and at the end; hyperindex mode, complex64, the leaves on the GPU before timing, every
repeat kept, the mean as the statistic. Before a block the network is rebuilt and its hash checked. What
differs:

- **Repeats.** 1 warm-up, then as many repeats as fit in `--cap` (120) seconds of measured time, at least
  `--min-repeats` (5), at most `--max-repeats` (50). A timing done under the rule has status `ok`, and its
  `protocol` holds the rule and the number of repeats it came to.
- **What is attempted.** Every plan that compiles and needs at most `--max-gb` (15.8, the card) by the count
  with copies (`bl_core.step_memory`); one that runs out of memory is recorded as `oom`. A plan whose warm-up
  run is over `--max-run` seconds, or whose corrected prediction is, is not repeated (`slow`, `skipped`).
- **Predictions.** Each timing's `program` holds the cost model's predicted seconds with the stored
  calibrations (`pred_a_s`, `pred_b_s`) and, with `--calibrate`, with a quick calibration of this GPU made at
  the start of the session (`pred_here_s`; the file is the timing's `calibration`).

Sessions: `s1`, every network; `s2`, a fifth of them again on another node (`s2` in
`results/bl_time_circuits.csv`). `inventory` writes that file, `results/bl_time_inventory.csv` (one row per
planned timing) and `results/bl_time_shards.csv`. `run` writes `<out>/timings/<session>/<circuit>.jsonl` and
one JSON file per task; a rerun skips finished circuits. `collect` puts the timing records into the datasets
their plans belong to, validates them, and writes `results/bl_timings.csv` and `results/bl_sessions.csv`.
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402

RESULTS = B.RESULTS
DATASET = RESULTS / "bench_large_v1"
EXT = (RESULTS / "bench_large_v1_ext_cotengra",)
SIZES = (RESULTS / "bl_planning.csv", RESULTS / "bl_ext_cotengra_planning.csv")
SESSIONS = ("s1", "s2", "a1")  # reference, its repeat on another node, the additions
BIAS = 1.12  # measured / predicted seconds on the stage 1 probes; used for the budget only
OVERHEAD_S = 15.0  # per timed plan: leaves to the GPU, compile, sizes


def load_plans(dataset, ext) -> tuple:
    """(main dataset, {circuit: plan records of all datasets}, {plan id: dataset directory})."""
    from qctn.bench import Dataset

    main = Dataset.load(dataset)
    by_c: dict[str, list] = {}
    home: dict[str, str] = {}
    steps = dict(main.steps)
    for d, ds in [(str(dataset), main)] + [(str(e), Dataset.load(e)) for e in ext if Path(e).exists()]:
        steps.update(ds.steps)
        for p in ds.plans:
            by_c.setdefault(p["circuit"], []).append(p)
            home[p["id"]] = d
    main.steps = steps
    return main, by_c, home


def block_of(circuit: str, plans: list[dict], session: str):
    from qctn.bench.protocol import block_order, distinct, stable_seed

    return block_order(distinct([p for p in plans if p["repeat"] == 0 and p["hash"]]), [],
                       seed=stable_seed(circuit, "hyper", session))


def skip_reason(size: dict, a) -> str:
    """Why a plan is not attempted ('' if it is): from its size (`bl_core.plan_size`)."""
    if "error" in size and isinstance(size["error"], str):
        return f"compile: {size['error']}"
    if size["peak_copy_gb"] > a.max_gb:
        return f"memory: {size['peak_copy_gb']:.3g} GB with copies > {a.max_gb:g} GB"
    if size["pred_a_s"] * BIAS > a.max_run:
        return f"predicted_slow: {size['pred_a_s'] * BIAS:.3g} s per run > {a.max_run:g} s"
    return ""


def plan_seconds(pred_s: float, a) -> float:
    """GPU seconds to time a plan predicted at `pred_s` (uncorrected) under the rule."""
    t = pred_s * BIAS
    return (1 + B.repeats_for(t, a.cap, a.min_repeats, a.max_repeats)) * t + OVERHEAD_S


# ---------------------------------------------------------------- inventory (CPU)

def pick_s2(sl: pd.DataFrame) -> set[str]:
    """About a fifth of the networks with a plan that fits, spread over the groups and over the run time."""
    sl = sl[(sl.generators_fit_10s > 0) | (sl.generators_fit_1s > 0)]
    big = sl.beyond_grid_share > 0.3
    groups = [(sl[(sl.role == "candidate") & big], 9), (sl[(sl.role == "candidate") & ~big], 2),
              (sl[sl.role == "near"], 3), (sl[sl.role == "frontier"], 4)]
    out = set()
    for d, k in groups:
        d = d.assign(_t=d.mf_pred_corrected_s.fillna(d.best_pred_corrected_s)).sort_values(["_t", "circuit"])
        idx = sorted({round(i * (len(d) - 1) / max(k - 1, 1)) for i in range(k)})
        out |= set(d.circuit.iloc[idx])
    return out


def inventory(a) -> None:
    main, by_c, _ = load_plans(a.dataset, a.ext)
    sizes = pd.concat([pd.read_csv(f) for f in a.sizes if Path(f).exists()]).drop_duplicates("plan")
    sizes = sizes[sizes.plan.notna()].set_index("plan")
    circ = pd.read_csv(a.circuits_file)
    sessions = a.sessions.split(",")
    if "s2" in sessions:  # the reference set: roles from the size list, and the second session's sample
        sl = pd.read_csv(a.size_list).set_index("circuit")
        s2 = pick_s2(sl.reset_index())
        circ = circ.assign(role=circ.circuit.map(sl.role), s2=circ.circuit.isin(s2))
    else:
        circ = circ.assign(role=circ["role"] if "role" in circ else "", s2=False)
    circ.to_csv(RESULTS / f"bl_time_circuits{a.tag}.csv", index=False)
    rows = []
    for r in circ.itertuples():
        for s in sessions:
            if s == "s2" and not r.s2:
                continue
            for k, (p, role, control) in enumerate(block_of(r.circuit, by_c.get(r.circuit, []), s)):
                z = sizes.loc[p["hash"]].to_dict()
                skip = skip_reason(z, a)
                rows.append(dict(session=s, circuit=r.circuit, family=r.family, role_of_network=r.role,
                                 tensors=r.tensors, block_position=k, plan_id=p["id"], plan=p["hash"],
                                 generator=p["generator"], time_limit=p["time_limit"], role=role, control=control,
                                 peak_copy_gb=z.get("peak_copy_gb"), pred_a_s=z.get("pred_a_s"), skip=skip,
                                 pred_s=plan_seconds(z["pred_a_s"], a) if not skip else 0.5))
    df = pd.DataFrame(rows)
    # controls are not run when the MinFill plan's first timing is skipped
    mf_skip = set(map(tuple, df[(df.control == "start") & (df.skip != "")][["session", "circuit"]].values))
    drop = df.control.isin(["mid", "end"]) & np.array([k in mf_skip for k in zip(df.session, df.circuit)], bool)
    df = df[~drop]
    df.to_csv(RESULTS / f"bl_time_inventory{a.tag}.csv", index=False)
    load = df.groupby(["session", "circuit"]).pred_s.sum() + 10.0  # building the network
    out = []
    for s, n in ((s, a.shards2 if s == "s2" else a.shards) for s in sessions):
        heap = [(0.0, k) for k in range(n)]
        for c, sec in load[s].sort_values(ascending=False).items():
            tot, k = heapq.heappop(heap)
            out.append(dict(session=s, circuit=c, shard=k, pred_s=round(float(sec), 1)))
            heapq.heappush(heap, (tot + sec, k))
    sh = pd.DataFrame(out)
    sh.to_csv(RESULTS / f"bl_time_shards{a.tag}.csv", index=False)
    df["skip_kind"] = df.skip.str.split(":").str[0]
    print(df.groupby(["session", "skip_kind"]).size().unstack(fill_value=0).to_string())
    print(df[df.skip == ""].groupby(["session", "generator"]).size().unstack(fill_value=0).to_string())
    print("networks:", df.groupby("session").circuit.nunique().to_dict(), "with a timed plan:",
          df[df.skip == ""].groupby("session").circuit.nunique().to_dict())
    print("predicted GPU hours:", (sh.groupby("session").pred_s.sum() / 3600).round(2).to_dict())
    print("per shard (h):", (sh.groupby(["session", "shard"]).pred_s.sum() / 3600).round(2).to_dict())


# ---------------------------------------------------------------- run (GPU)

def time_by_rule(prog, arrays, a):
    """1 warm-up, then repeats until `a.cap` seconds are measured, at least `a.min_repeats`, at most
    `a.max_repeats`. Returns the `Timing`; `status` is `ok` when the rule was carried out."""
    from qctn.execute import time_program

    tm = time_program(prog, arrays, backend=a.backend, warmup=1, repeats=a.max_repeats, budget=a.cap,
                      max_warmup=a.max_run)
    if tm.status == "budget":
        if len(tm.times) >= a.min_repeats:
            tm.status = "ok"
        else:  # a run of over cap / min_repeats seconds: the missing repeats, in a second pass
            more = time_program(prog, arrays, backend=a.backend, warmup=0, repeats=a.min_repeats - len(tm.times))
            tm.times += more.times
            tm.wall += more.wall
            tm.status = more.status
    return tm


def run_circuit(row: dict, plans: list[dict], net: dict, ds, a, env: dict, counter: list[int], out_dir: Path,
                mods: dict) -> dict:
    from qctn.bench import from_ssa, make, network_hash
    from qctn.bench.protocol import DTYPE, PROTOCOL
    from qctn.bench.provenance import device_state
    from qctn.execute import compile_plan

    t0 = time.time()
    _, _, tn, arrays = B.network_of(row)
    h = network_hash(tn, arrays)
    if h != net["hash"]:
        return dict(circuit=row["circuit"], error=f"network hash {h} differs from the record's {net['hash']}")
    leaves = list(tn.tensors)
    build_s = time.time() - t0
    rule = dict(PROTOCOL, warmup=1, rule="cap", cap_s=a.cap, min_repeats=a.min_repeats, max_repeats=a.max_repeats,
                max_run_s=a.max_run, max_gb=a.max_gb, timer="cuda_event" if a.backend == "cupy" else "perf_counter")
    part = out_dir / f"{row['circuit']}.jsonl.part"
    n_timed = 0
    done: dict[str, tuple] = {}
    mf_failed = False
    state = device_state() if a.backend == "cupy" else {}
    with open(part, "w") as f:
        for k, (p, role, control) in enumerate(block_of(row["circuit"], plans, a.session)):
            if role == "control" and mf_failed:
                continue
            if p["hash"] not in done:
                t1 = time.time()
                try:
                    prog = compile_plan(tn, from_ssa(leaves, ds.steps_of(p)), hyper=True, arrays=arrays)
                    size = B.program_size(prog, mods)
                except ValueError as e:
                    prog, size = None, dict(error=str(e).split(": ")[-1])
                size["compile_s"] = round(time.time() - t1, 4)
                done[p["hash"]] = (prog, size, skip_reason(size, a))
            prog, size, skip = done[p["hash"]]
            keep = ("ops", "log2_flops", "max_rank", "peak_gb", "peak_copy_gb", "steps_beyond_grid",
                    "beyond_grid_share", "compile_s") + tuple(f"pred_{m}_s" for m in mods)
            rec = dict(plan=p["hash"], plan_id=p["id"], network=net["hash"], circuit=row["circuit"], role=role,
                       control=control, mode="hyper", dtype=DTYPE, backend=a.backend, versions=env["versions"],
                       device=env["device"]["model"], session=env["session"], position=counter[0],
                       block_position=k, node=env["node"], gpu_index=env["device"]["index"],
                       calibration=env.get("calibration"), program={x: size[x] for x in keep if x in size})
            counter[0] += 1
            if state:
                rec["device_state"] = state
            if skip:
                rec.update(status=f"skipped: {skip}", times=[], warmup_times=[], result=None,
                           protocol=dict(rule, repeats=a.max_repeats))
            else:
                tm = time_by_rule(prog, arrays, a)
                rec.update(status=tm.status, times=[round(t, 9) for t in tm.times],
                           warmup_times=[round(t, 9) for t in tm.warmup],
                           result=None if tm.result is None else [tm.result.real, tm.result.imag],
                           protocol=dict(rule, repeats=len(tm.times) if tm.status == "ok" else a.max_repeats))
                n_timed += 1
            if control == "start" and rec["status"] != "ok":
                mf_failed = True
            f.write(json.dumps(make("timing", **rec)) + "\n")
            f.flush()
            mean = float(np.mean(rec["times"])) if rec["times"] else float("nan")
            print(f"{time.strftime('%H:%M:%S')} {p['id']} {role}{'/' + control if control else ''}: "
                  f"{rec['status'][:60]}, {len(rec['times'])} repeats, mean {mean:.4g} s, predicted "
                  f"{size.get('pred_a_s', float('nan')):.4g} s, {size.get('peak_copy_gb', float('nan')):.3g} GB",
                  flush=True)
    part.rename(out_dir / f"{row['circuit']}.jsonl")
    return dict(circuit=row["circuit"], timed=n_timed, build_s=round(build_s, 2), seconds=round(time.time() - t0, 1))


def run(a) -> None:
    from qctn.bench.provenance import device, device_state, library_versions, node_name

    from p4full_timing import gpu_snapshot, node_snapshot

    gpu = a.backend == "cupy"
    state0 = device_state() if gpu else {}  # before this process touches the device
    ds, by_c, _ = load_plans(a.dataset, a.ext)
    nets = {n["circuit"]: n for n in ds.networks}
    circ = pd.read_csv(a.circuits_file).set_index("circuit", drop=False)
    k = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    if a.circuits:
        mine = a.circuits.split(",")
    else:
        sh = pd.read_csv(a.shards_file)
        mine = sh[(sh.session == a.session) & (sh.shard == k)].sort_values("pred_s", ascending=False).circuit.tolist()
    job = os.environ.get("SLURM_JOB_ID") or f"local{os.getpid()}"
    env = dict(session=f"{a.session}-{job}", node=node_name(), versions=library_versions(a.backend),
               device=device(a.backend), slurm_job=os.environ.get("SLURM_JOB_ID"),
               partition=os.environ.get("SLURM_JOB_PARTITION"), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
               device_state_start=state0)
    out = Path(a.out)
    tdir = out / "timings" / a.session
    for d in (tdir, out / "tasks", out / "cal"):
        d.mkdir(parents=True, exist_ok=True)
    info = dict(shard=k, args=vars(a), env=env, start=node_snapshot(env["node"]) if gpu else None, circuits=[],
                skipped_done=[])
    task_file = out / "tasks" / f"{env['session']}_shard{max(k, 0):03d}.json"
    task_file.write_text(json.dumps(info, indent=1))
    print(json.dumps(env), flush=True)
    if state0.get("others") and not a.allow_shared:
        info["refused"] = f"{state0['others']} other process(es) on the GPU ({state0['others_mib']} MiB)"
        task_file.write_text(json.dumps(info, indent=1))
        sys.exit(f"{env['node']} GPU {env['device']['index']}: {info['refused']}; not timing on a shared device")
    mods = B.models()
    t0 = time.time()
    if a.calibrate:
        from qctn.cost import calibration as C
        from qctn.cost.__main__ import QUICK

        m = C.measure(a.backend, progress=lambda s: print(s, flush=True), **QUICK)
        C.fit(m).save(out / "cal" / f"{env['session']}.json")
        mods["here"] = C.fit(m)
        env["calibration"] = f"results/bl_cal/{env['session']}.json"
        info["calibration_s"] = m["seconds"]
        print(f"{time.strftime('%H:%M:%S')} quick calibration: {m['seconds']} s", flush=True)
    counter = [0]
    for c in mine:
        if (tdir / f"{c}.jsonl").exists():
            info["skipped_done"].append(c)
            continue
        if a.deadline is not None and time.time() - t0 > a.deadline:
            info["stopped_at_deadline"] = c
            break
        before = gpu_snapshot()[0] if gpu else None
        res = run_circuit(circ.loc[c].to_dict(), by_c.get(c, []), nets[c], ds, a, env, counter, tdir, mods)
        res.update(gpu_before=before, gpu_after=gpu_snapshot()[0] if gpu else None)
        info["circuits"].append(res)
        task_file.write_text(json.dumps(info, indent=1))
    info.update(end=node_snapshot(env["node"]) if gpu else None, seconds=round(time.time() - t0, 1))
    task_file.write_text(json.dumps(info, indent=1))
    print(f"{env['session']} shard {k}: {len(info['circuits'])} circuits in {info['seconds']} s, "
          f"{len(info['skipped_done'])} already done", flush=True)


# ---------------------------------------------------------------- collect

def collect(a) -> None:
    from qctn.bench import Dataset, read_jsonl, stats, write_jsonl

    main, by_c, home = load_plans(a.dataset, a.ext)
    plan = {p["id"]: p for ps in by_c.values() for p in ps}
    timings = []
    for raw in a.raw:
        for f in sorted(Path(raw).glob("timings/*/*.jsonl")):
            timings += read_jsonl(f)
        for f in sorted(Path(raw).glob("cal/*.json")):
            (RESULTS / "bl_cal").mkdir(exist_ok=True)
            shutil.copy(f, RESULTS / "bl_cal" / f.name)
    timings.sort(key=lambda t: (t["session"], t["position"]))
    for d in sorted(set(home.values())):
        ds = Dataset.load(d)
        ds.timings = [t for t in timings if home.get(t["plan_id"]) == d]
        problems = ds.validate()
        if problems:
            sys.exit(f"invalid dataset {d}:\n" + "\n".join(problems[:20]))
        write_jsonl(Path(d) / Dataset.FILES["timings"], ds.timings)  # only this file: the others are unchanged
        print(f"{len(ds.timings)} timing records -> {d}")
    rows = []
    for t in timings:
        p = plan[t["plan_id"]]
        rows.append(dict(session=t["session"].split("-")[0], session_id=t["session"], node=t["node"],
                         gpu_index=t["gpu_index"], position=t["position"], block_position=t["block_position"],
                         circuit=t["circuit"], plan=t["plan"], plan_id=t["plan_id"], generator=p["generator"],
                         time_limit=p["time_limit"], role=t["role"], control=t["control"],
                         status=t["status"].split(":")[0], status_text=t["status"], warmup_s=(t["warmup_times"] or [None])[0],
                         **stats(t["times"]), **t["program"],
                         extension=Path(home[t["plan_id"]]).name != Path(a.dataset).name))
    df = pd.DataFrame(rows)
    df["cv"] = df["std"] / df["mean"]
    df.to_csv(RESULTS / f"bl_timings{a.tag}.csv", index=False)
    srows = []
    for raw in a.raw:
        for f in sorted(Path(raw).glob("tasks/*.json")):
            i = json.loads(f.read_text())
            e = i["env"]
            g0 = ((i.get("start") or {}).get("gpus") or [{}])[0]
            srows.append(dict(session=e["session"], shard=i["shard"], node=e["node"], gpu_index=e["device"]["index"],
                              device=e["device"]["model"], partition=e.get("partition"), job=e.get("slurm_job"),
                              circuits=len(i["circuits"]), timings=int((df.session_id == e["session"]).sum()),
                              seconds=i.get("seconds"), calibration_s=i.get("calibration_s"),
                              errors=sum("error" in c for c in i["circuits"]), refused=i.get("refused"),
                              gpu_util_start=g0.get("utilization.gpu"), gpu_mem_start=g0.get("memory.used"),
                              node_alloc_start=(i.get("start") or {}).get("node_alloc"),
                              node_jobs_start=len((i.get("start") or {}).get("node_jobs") or []),
                              node_jobs_end=len((i.get("end") or {}).get("node_jobs") or [])))
    pd.DataFrame(srows).to_csv(RESULTS / f"bl_sessions{a.tag}.csv", index=False)
    print(df.groupby(["session", "extension", "role"]).status.value_counts().unstack(fill_value=0).to_string())
    print("GPU hours:", round(sum(s["seconds"] or 0 for s in srows) / 3600, 2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "run", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", default=str(DATASET))
        p.add_argument("--ext", nargs="*", default=[str(e) for e in EXT], help="datasets whose plans join the blocks")
        p.add_argument("--circuits-file", default=str(RESULTS / "bl_circuits.csv"))
        p.add_argument("--tag", default="", help="suffix of the result tables (e.g. _add for the additions)")
    for name in ("inventory", "run"):
        p = sub.choices[name]
        p.add_argument("--max-gb", type=float, default=B.CARD_GB, help="by the count with copies; OOM is caught")
        p.add_argument("--max-run", type=float, default=60.0, help="seconds per run above which a plan isn't repeated")
        p.add_argument("--cap", type=float, default=120.0, help="measured seconds per plan")
        p.add_argument("--min-repeats", type=int, default=5)
        p.add_argument("--max-repeats", type=int, default=50)
    p = sub.choices["inventory"]
    p.add_argument("--sizes", nargs="*", default=[str(s) for s in SIZES])
    p.add_argument("--size-list", default=str(RESULTS / "bl_size_list.csv"))
    p.add_argument("--shards", type=int, default=8, help="shards of session s1")
    p.add_argument("--shards2", type=int, default=2, help="shards of session s2")
    p.add_argument("--sessions", default="s1,s2", help="sessions to plan; without s2 every network is in each")
    p = sub.choices["run"]
    p.add_argument("--out", required=True)
    p.add_argument("--session", required=True, choices=SESSIONS)
    p.add_argument("--shard", type=int, default=None, help="default: $SLURM_ARRAY_TASK_ID")
    p.add_argument("--shards-file", default=str(RESULTS / "bl_time_shards.csv"))
    p.add_argument("--circuits", default="", help="these circuits instead of a shard")
    p.add_argument("--deadline", type=float, default=None, help="no new circuit after this many seconds")
    p.add_argument("--backend", default="cupy", help="numpy: CPU, for tests")
    p.add_argument("--calibrate", action="store_true", help="a quick calibration of this device first")
    p.add_argument("--allow-shared", action="store_true", help="time even if another process is on the GPU")
    sub.choices["collect"].add_argument("--raw", nargs="+", required=True)
    a = ap.parse_args(argv)
    {"inventory": inventory, "run": run, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
