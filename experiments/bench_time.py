"""Benchmark, step 2: time our generators' plans with the CuPy executor, noise controls included.

    # CPU, once: what will be timed, predicted GPU time, shards per session
    PYTHONPATH=src .venv/bin/python experiments/bench_time.py inventory [--shards 12] [--shards2 3]
    # GPU, one Slurm array task per shard (scripts/slurm/bench_time.sbatch)
    PYTHONPATH=src .venv/bin/python experiments/bench_time.py run --session s1 --shard K --out results/raw/bench/time1
    # afterwards: the dataset's timing records
    PYTHONPATH=src .venv/bin/python experiments/bench_time.py collect --raw results/raw/bench/time1 [more runs]

Input: the dataset written by `bench_generate.py collect` (`results/bench_v1`) and `results/bench_circuits.csv`.

A circuit's plans run back to back in one process on one GPU (a block), as `qctn.bench.protocol` lays it out:
each distinct plan of repeat 0 once (plans with the same step list are timed once, under the first record in
`plan_sort_key` order, and linked by hash), in a seeded random order, with the MinFill plan at the start, in
the middle and at the end. Per plan: complex64, 1 warm-up and 50 measured runs, every run's time kept
(`qctn.execute.time_program`). Before a block the network is rebuilt and its hash compared with the network
record; a mismatch stops that circuit.

Sessions (`--session`; a session is one process, named `<session>-<Slurm job>`):

- `s1`: every circuit in hyperindex mode. On the sampled circuits (`sample` in `bench_circuits.csv`), plans that
  several generators produced are timed again in that block under each further generator's name
  (`qctn.bench.protocol.duplicates`, at most `--max-dups` per circuit, role `duplicate`), and a dense block
  follows;
- `s2`: the sampled circuits again in hyperindex mode, to be run on another node.

The dense blocks and the `s2` blocks are extras: `inventory` leaves out those predicted to take more than
`--extra-cap` seconds (column `dropped` in the inventory), to keep the GPU time for the reference blocks. A
session refuses to start on a GPU another process is using (`--allow-shared` overrides).

`inventory` writes `results/bench_inventory.csv` (one row per planned timing: circuit, mode, session, plan id,
role, control, compiled size from the plan record's `cost`, predicted run time, `skip`, `dropped`) and
`results/bench_shards.csv` (session, circuit, shard, predicted seconds, the modes of its blocks). Skip rules as
in the phase 4 full run:
`compile` (the plan record has no compiled size in that mode: over 52 einsum labels), `memory` (largest sum of
live tensors over `--max-gb`), `predicted_slow` (over `--max-run` seconds per run, by `results/p4_estimate.csv`).
Skipped plans get a timing record with that status and no times.

`run` writes `<out>/timings/<session>/<circuit>.jsonl` (`.part` until the circuit is complete; a rerun skips
finished circuits) and one JSON file per task in `<out>/tasks/` (environment, the node's GPU allocation and
`nvidia-smi` at start and end, the GPU's state before and after each circuit). `collect` puts the timing
records into the dataset and validates it.
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_generate import DATASET, RESULTS, network_of  # noqa: E402
from p4full_timing import fit_coefficients, gpu_snapshot, node_snapshot  # noqa: E402

ITEMSIZE = 8  # complex64
SESSIONS = ("s1", "s2")
# PCI buses of a DGX-1's eight GPUs in the order of the node's GPU indices (checked against `scontrol show job -d`)
DGX1_BUSES = ("06", "07", "0a", "0b", "85", "86", "89", "8a")


def modes_of(session: str, sampled: bool) -> tuple[str, ...]:
    """The blocks a circuit can have in a session; `inventory` drops the extra ones that are too long."""
    return ("hyper", "dense") if (session == "s1" and sampled) else ("hyper",)


def planned(plans: list[dict], dups: bool, max_dups: int) -> tuple[list[dict], list[dict]]:
    """(distinct plans of repeat 0, records to time again as duplicates) for one circuit."""
    from qctn.bench.protocol import distinct, duplicates

    rep0 = [p for p in plans if p["repeat"] == 0 and p["hash"]]
    return distinct(rep0), (duplicates(rep0, max_dups) if dups else [])


def size_of(plan: dict, mode: str, coef, max_gb: float, max_run: float) -> dict:
    """Compiled size, predicted run time and skip reason from the plan record's `cost`."""
    c = (plan.get("cost") or {}).get(mode) or {"error": "no compiled size"}
    if "error" in c:
        return dict(skip=f"compile: {c['error']}")
    a, b, k = coef
    flops = 2.0 ** c["log2_flops"] if c["log2_flops"] is not None else float("inf")
    peak = 2.0 ** c["log2_peak_gb"] if c["log2_peak_gb"] is not None else 0.0
    out = dict(ops=c["ops"], log2_flops=c["log2_flops"], max_rank=c["max_rank"], peak_gb=peak,
               pred_run_s=a + b * c["ops"] + k * flops, skip="")
    if peak > max_gb:
        out["skip"] = f"memory: peak {peak:.3g} GB > {max_gb:g} GB"
    elif out["pred_run_s"] > max_run:
        out["skip"] = f"predicted_slow: {out['pred_run_s']:.3g} s per run > {max_run:g} s"
    return out


def block_of(circuit: str, plans: list[dict], mode: str, session: str, sampled: bool, max_dups: int):
    """Duplicates are re-timed only in the reference block: session s1, hyperindex mode, sampled circuits."""
    from qctn.bench.protocol import block_order, stable_seed

    d, dups = planned(plans, sampled and session == "s1" and mode == "hyper", max_dups)
    return block_order(d, dups, seed=stable_seed(circuit, mode, session))


# ---------------------------------------------------------------- inventory (CPU)

def inventory(a) -> None:
    from qctn.bench import Dataset

    ds = Dataset.load(a.dataset)
    circ = pd.read_csv(a.circuits_file)
    coefs = fit_coefficients()
    by_c: dict[str, list] = {}
    for p in ds.plans:
        by_c.setdefault(p["circuit"], []).append(p)
    rows = []
    for r in circ.itertuples():
        for s in SESSIONS:
            if s == "s2" and not r.sample:
                continue
            for mode in modes_of(s, bool(r.sample)):
                for k, (p, role, control) in enumerate(block_of(r.circuit, by_c.get(r.circuit, []), mode, s,
                                                                bool(r.sample), a.max_dups)):
                    rows.append(dict(session=s, circuit=r.circuit, family=r.family, tensors=r.tensors, mode=mode,
                                     block_position=k, plan_id=p["id"], plan=p["hash"], generator=p["generator"],
                                     time_limit=p["time_limit"], role=role, control=control,
                                     **size_of(p, mode, coefs[mode], a.max_gb, a.max_run)))
    df = pd.DataFrame(rows)
    # GPU seconds of a block: the runs, plus per timing a transfer and bookkeeping share
    df["pred_s"] = np.where(df.skip.fillna("") == "", df.pred_run_s * (a.warmup + a.repeats) + 0.3, 0.0) + 0.1
    block = df.groupby(["session", "circuit", "mode"]).pred_s.sum()
    # The extra blocks (dense mode, second session) are dropped where they are predicted to take over the cap.
    extra = [(s, c, m) for (s, c, m), sec in block.items() if (s, m) != ("s1", "hyper") and sec > a.extra_cap]
    df["dropped"] = [k in set(extra) for k in zip(df.session, df.circuit, df["mode"])]
    df.to_csv(RESULTS / "bench_inventory.csv", index=False)
    keep = df[~df.dropped]
    load = keep.groupby(["session", "circuit"]).pred_s.sum() + 5.0  # 5 s per circuit: building the network
    modes = keep.groupby(["session", "circuit"])["mode"].agg(lambda x: ",".join(dict.fromkeys(x)))
    out = []
    for s, n in (("s1", a.shards), ("s2", a.shards2)):
        heap = [(0.0, k) for k in range(n)]
        for c, sec in load[s].sort_values(ascending=False).items():
            tot, k = heapq.heappop(heap)
            out.append(dict(session=s, circuit=c, shard=k, pred_s=round(float(sec), 1), modes=modes[(s, c)]))
            heapq.heappush(heap, (tot + sec, k))
    sh = pd.DataFrame(out)
    sh.to_csv(RESULTS / "bench_shards.csv", index=False)
    print(keep.groupby(["session", "mode", "role"]).size().to_string())
    print(keep.assign(skip=keep.skip.fillna("").str.split(":").str[0]).groupby(["session", "mode"]).skip
          .value_counts().to_string())
    print(f"extra blocks over {a.extra_cap:g} s, dropped:", sorted(extra))
    print("blocks:", keep.drop_duplicates(["session", "circuit", "mode"]).groupby(["session", "mode"]).size().to_dict())
    print("predicted GPU hours:", (sh.groupby("session").pred_s.sum() / 3600).round(2).to_dict())
    print("per shard (s):", sh.groupby(["session", "shard"]).pred_s.sum().round(0).to_dict())


# ---------------------------------------------------------------- run (GPU)

def run_circuit(row: dict, plans: list[dict], net: dict, ds, a, coefs, env: dict, counter: list[int],
                out_dir: Path, modes: tuple[str, ...] | None = None) -> dict:
    """Time one circuit's blocks. `modes`: the blocks to run (from the shards file); default `modes_of`."""
    from qctn.bench import from_ssa, make, network_hash
    from qctn.bench.protocol import DTYPE, PROTOCOL
    from qctn.bench.provenance import device_state
    from qctn.execute import compile_plan, time_program

    t0 = time.time()
    _, _, tn, arrays = network_of(row)
    h = network_hash(tn, arrays)
    if h != net["hash"]:
        return dict(circuit=row["circuit"], error=f"network hash {h} differs from the record's {net['hash']}")
    leaves = list(tn.tensors)
    build_s = time.time() - t0
    sampled = bool(row["sample"])
    protocol = dict(PROTOCOL, warmup=a.warmup, repeats=a.repeats, budget_s=a.budget, max_run_s=a.max_run,
                    timer="cuda_event" if a.backend == "cupy" else "perf_counter")
    part = out_dir / f"{row['circuit']}.jsonl.part"
    n_timed = 0
    with open(part, "w") as f:
        for mode in modes or modes_of(a.session, sampled):
            programs: dict[str, tuple] = {}
            mf_failed = False
            state = device_state() if a.backend == "cupy" else {}
            for k, (p, role, control) in enumerate(block_of(row["circuit"], plans, mode, a.session, sampled,
                                                            a.max_dups)):
                if role == "control" and mf_failed:
                    continue
                if p["hash"] not in programs:
                    st = size_of(p, mode, coefs[mode], a.max_gb, a.max_run)
                    prog = None
                    if not st["skip"]:
                        t1 = time.time()
                        prog = compile_plan(tn, from_ssa(leaves, ds.steps_of(p)), hyper=(mode == "hyper"),
                                            arrays=arrays)
                        st["compile_s"] = round(time.time() - t1, 4)
                    programs[p["hash"]] = (prog, st)
                prog, st = programs[p["hash"]]
                rec = dict(plan=p["hash"], plan_id=p["id"], network=net["hash"], circuit=row["circuit"], role=role,
                           control=control, mode=mode, dtype=DTYPE, backend=a.backend,
                           versions=env["versions"], device=env["device"]["model"], protocol=protocol,
                           session=env["session"], position=counter[0], block_position=k, node=env["node"],
                           gpu_index=env["device"]["index"], calibration=a.calibration,
                           program={x: st[x] for x in ("ops", "log2_flops", "max_rank", "peak_gb", "pred_run_s",
                                                       "compile_s") if x in st})
                counter[0] += 1
                if state:
                    rec["device_state"] = state
                if st["skip"]:
                    rec.update(status=f"skipped: {st['skip']}", times=[], warmup_times=[], result=None)
                else:
                    tm = time_program(prog, arrays, backend=a.backend, warmup=a.warmup, repeats=a.repeats,
                                      budget=a.budget, max_warmup=a.max_run)
                    rec.update(status=tm.status, times=[round(t, 9) for t in tm.times],
                               warmup_times=[round(t, 9) for t in tm.warmup],
                               result=None if tm.result is None else [tm.result.real, tm.result.imag])
                    n_timed += 1
                if control == "start" and rec["status"] != "ok":
                    mf_failed = True
                f.write(json.dumps(make("timing", **rec)) + "\n")
                f.flush()
                print(f"{time.strftime('%H:%M:%S')} {p['id']} {mode} {role}{'/' + control if control else ''}: "
                      f"{rec['status']} mean={np.mean(rec['times']) if rec['times'] else float('nan'):.4g}s",
                      flush=True)
    part.rename(out_dir / f"{row['circuit']}.jsonl")
    return dict(circuit=row["circuit"], timed=n_timed, build_s=round(build_s, 2), seconds=round(time.time() - t0, 1))


def run(a) -> None:
    from qctn.bench import Dataset
    from qctn.bench.provenance import device, device_state, library_versions, node_name

    gpu = a.backend == "cupy"
    state0 = device_state() if gpu else {}  # before this process touches the device
    ds = Dataset.load(a.dataset)
    nets = {n["circuit"]: n for n in ds.networks}
    by_c: dict[str, list] = {}
    for p in ds.plans:
        by_c.setdefault(p["circuit"], []).append(p)
    circ = pd.read_csv(a.circuits_file).set_index("circuit", drop=False)
    k = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    block_modes: dict[str, tuple] = {}
    if a.circuits:
        mine = a.circuits.split(",")
    else:
        sh = pd.read_csv(a.shards_file)
        sh = sh[(sh.session == a.session) & (sh.shard == k)].sort_values("pred_s", ascending=False)
        mine = sh.circuit.tolist()
        block_modes = {r.circuit: tuple(r.modes.split(",")) for r in sh.itertuples()}
    job = os.environ.get("SLURM_JOB_ID") or f"local{os.getpid()}"
    env = dict(session=f"{a.session}-{job}", node=node_name(), versions=library_versions(a.backend),
               device=device(a.backend), slurm_job=os.environ.get("SLURM_JOB_ID"),
               array_job=os.environ.get("SLURM_ARRAY_JOB_ID"), array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
               partition=os.environ.get("SLURM_JOB_PARTITION"), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    out = Path(a.out)
    tdir = out / "timings" / a.session
    tdir.mkdir(parents=True, exist_ok=True)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    env["device_state_start"] = state0
    info = dict(shard=k, args=vars(a), env=env, start=node_snapshot(env["node"]) if gpu else None, circuits=[],
                skipped_done=[])
    task_file = out / "tasks" / f"{env['session']}_shard{max(k, 0):03d}.json"
    task_file.write_text(json.dumps(info, indent=1))
    print(json.dumps(env), flush=True)
    if state0.get("others") and not a.allow_shared:
        info["refused"] = f"{state0['others']} other process(es) on the GPU ({state0['others_mib']} MiB)"
        task_file.write_text(json.dumps(info, indent=1))
        sys.exit(f"{env['node']} GPU {env['device']['index']}: {info['refused']}; not timing on a shared device "
                 "(--allow-shared to do it anyway)")
    coefs = fit_coefficients()
    counter = [0]
    t0 = time.time()
    for c in mine:
        if (tdir / f"{c}.jsonl").exists():
            info["skipped_done"].append(c)
            continue
        if a.deadline is not None and time.time() - t0 > a.deadline:
            info["stopped_at_deadline"] = c
            break
        before = gpu_snapshot()[0] if gpu else None
        res = run_circuit(circ.loc[c].to_dict(), by_c.get(c, []), nets[c], ds, a, coefs, env, counter, tdir,
                          block_modes.get(c))
        res.update(gpu_before=before, gpu_after=gpu_snapshot()[0] if gpu else None)
        info["circuits"].append(res)
        task_file.write_text(json.dumps(info, indent=1))
    info.update(end=node_snapshot(env["node"]) if gpu else None, seconds=round(time.time() - t0, 1))
    task_file.write_text(json.dumps(info, indent=1))
    print(f"{env['session']} shard {k}: {len(info['circuits'])} circuits in {info['seconds']} s, "
          f"{len(info['skipped_done'])} already done", flush=True)


# ---------------------------------------------------------------- collect

def collect(a) -> None:
    from qctn.bench import Dataset, read_jsonl

    ds = Dataset.load(a.dataset)
    timings = []
    for raw in a.raw:
        for f in sorted(Path(raw).glob("timings/*/*.jsonl")):
            timings += read_jsonl(f)
    timings.sort(key=lambda t: (t["session"], t["position"]))
    # The node's GPU index. Sessions started before `provenance.device` asked Slurm for it recorded
    # nvidia-smi's index, which is 0 inside a job confined to its GPU; for those it follows from the PCI bus.
    index = {}
    for raw in a.raw:
        for f in sorted(Path(raw).glob("tasks/*.json")):
            i = json.loads(f.read_text())
            dev = i["env"]["device"]
            bus = (((i.get("start") or {}).get("gpus") or [{}])[0].get("pci.bus_id") or "")[-7:-5].lower()
            if dev.get("index_from") == "slurm":
                index[i["env"]["session"]] = dev["index"]
            elif bus in DGX1_BUSES:
                index[i["env"]["session"]] = DGX1_BUSES.index(bus)
    for t in timings:
        if t["session"] in index:
            t["gpu_index"] = index[t["session"]]
    ds.timings = timings
    problems = ds.validate()
    if problems:
        sys.exit("invalid dataset:\n" + "\n".join(problems[:20]))
    ds.save(a.dataset)
    t = pd.DataFrame([{k: r[k] for k in ("session", "mode", "role", "status", "node")} for r in timings])
    t["status"] = t.status.str.split(":").str[0]
    # one row per task: where and when it ran, what else the node was doing
    rows = []
    for raw in a.raw:
        for f in sorted(Path(raw).glob("tasks/*.json")):
            i = json.loads(f.read_text())
            e, g0 = i["env"], ((i.get("start") or {}).get("gpus") or [{}])[0]
            g1 = ((i.get("end") or {}).get("gpus") or [{}])[0]
            rows.append(dict(session=e["session"], shard=i["shard"], node=e["node"],
                             gpu_index=index.get(e["session"], e["device"]["index"]), device=e["device"]["model"],
                             partition=e.get("partition"), job=e.get("slurm_job"),
                             array_job=e.get("array_job"), circuits=len(i["circuits"]),
                             timings=int((t.session == e["session"]).sum()), seconds=i.get("seconds"),
                             errors=sum("error" in c for c in i["circuits"]),
                             gpu_util_start=g0.get("utilization.gpu"), gpu_mem_start=g0.get("memory.used"),
                             gpu_util_end=g1.get("utilization.gpu"), gpu_temp_end=g1.get("temperature.gpu"),
                             node_alloc_start=(i.get("start") or {}).get("node_alloc"),
                             node_jobs_start=len((i.get("start") or {}).get("node_jobs") or [])))
    pd.DataFrame(rows).to_csv(RESULTS / "bench_sessions.csv", index=False)
    print(f"{len(timings)} timing records -> {a.dataset}")
    print(t.groupby(["session", "node", "mode", "role"]).status.value_counts().to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "run", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", default=str(DATASET))
        p.add_argument("--circuits-file", default=str(RESULTS / "bench_circuits.csv"))
    for name in ("inventory", "run"):
        p = sub.choices[name]
        p.add_argument("--max-gb", type=float, default=15.0, help="the V100 has 15.8 GiB; OOM is caught")
        p.add_argument("--max-run", type=float, default=600.0)
        p.add_argument("--warmup", type=int, default=1)
        p.add_argument("--repeats", type=int, default=50)
        p.add_argument("--max-dups", type=int, default=3, help="re-timed duplicates per sampled circuit and mode")
    p = sub.choices["inventory"]
    p.add_argument("--shards", type=int, default=12, help="shards of session s1")
    p.add_argument("--shards2", type=int, default=3, help="shards of session s2")
    p.add_argument("--extra-cap", type=float, default=300.0,
                   help="predicted seconds above which a dense or second-session block is left out")
    p = sub.choices["run"]
    p.add_argument("--out", required=True)
    p.add_argument("--session", required=True, choices=SESSIONS)
    p.add_argument("--shard", type=int, default=None, help="default: $SLURM_ARRAY_TASK_ID")
    p.add_argument("--shards-file", default=str(RESULTS / "bench_shards.csv"))
    p.add_argument("--circuits", default="", help="these circuits instead of a shard")
    p.add_argument("--budget", type=float, default=600.0, help="measured seconds per plan")
    p.add_argument("--deadline", type=float, default=None, help="no new circuit after this many seconds")
    p.add_argument("--backend", default="cupy", help="numpy: CPU, for tests")
    p.add_argument("--calibration", default=None, help="pointer to a calibration of this device, stored as is")
    p.add_argument("--allow-shared", action="store_true", help="time even if another process is on the GPU")
    sub.choices["collect"].add_argument("--raw", nargs="+", required=True)
    a = ap.parse_args(argv)
    {"inventory": inventory, "run": run, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
