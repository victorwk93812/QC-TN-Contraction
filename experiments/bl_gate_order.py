"""Extra baseline: gate-order plan. Not one of the paper's seven generators.

    # CPU: the plans, their sizes, and what each network's block will time
    PYTHONPATH=src .venv/bin/python experiments/bl_gate_order.py plans [--shards 4]
    # GPU, one task per shard (scripts/slurm/bl_run.sbatch with --gres=gpu:1)
    PYTHONPATH=src .venv/bin/python experiments/bl_gate_order.py run --shard K --out results/raw/bl/gate_order
    # afterwards
    PYTHONPATH=src .venv/bin/python experiments/bl_gate_order.py collect --raw results/raw/bl/gate_order
    PYTHONPATH=src .venv/bin/python experiments/bl_gate_order.py analyze

**The plan** (`gate_order_steps`): contract the input vectors into one tensor (outer products), then every gate
tensor in circuit order, then the output vectors. The running tensor is the state vector, with one more axis
between the two halves of a two-qubit gate. No search: the plan follows from the circuit, and its planning time
is the time to write the steps down. It is a valid plan for the executor like any other.

**Networks** (`plans`): the reference set's arithmetic-bound candidates (`results/bl_res_circuits.csv`, group
`candidates, large steps`) and the frontier networks. Per network a `gate_order` plan record (generator version
"extra baseline: gate-order plan; ...") and copies of two plan records of the seven from
`results/bench_large_v1`: MinFill's and the fastest plan of the seven in the reference session (`best7`,
Girvan-Newman limit 30 s). They go into their own dataset, `results/bench_large_v1_ext_gate_order/`, so the
reference dataset is not touched. `results/bl_gate_order_plans.csv` has per network the gate-order plan's
sizes in both modes (`bl_core.program_size`: largest tensor, live tensors by the executor's count and with
copies, predicted seconds).

**Timing** (`run`): one block per network on one GPU, in this order: hyperindex mode, MinFill's plan (where it
ran in the reference session), the fastest plan of the seven (if it is another plan), the gate-order plan; then
dense mode, the gate-order plan. A plan is attempted up to the card's 15.8 GB by the count with copies. The
repeat rule is the reference session's (`bl_time.time_by_rule`: 1 warm-up, repeats up to 120 s of measured
time, at least 5, at most 50), with `--mf-cap` seconds instead of 120 for MinFill's plan, whose full timing is
in the reference session. Every timing records the contracted amplitude.

**Analysis** (`analyze`): `results/bl_res_gate_order.csv` (per network), `bl_res_gate_order_summary.csv` (sums
and counts), `bl_res_gate_order_strategies.csv` (the strategies table with gate order added),
`bl_res_gate_order_model.csv` (predicted against measured), `bl_res_gate_order_memory.csv`.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402
import bl_time as T  # noqa: E402

R = B.RESULTS
LABEL = "extra baseline: gate-order plan"
GENERATOR = "gate_order"
REFERENCE = R / "bench_large_v1"
DATASET = R / "bench_large_v1_ext_gate_order"
MODES = ("hyper", "dense")
RESOLVED = 0.027


def gate_order_steps(tn) -> list[tuple[str, str, str]]:
    """The gate-order plan of a network built with inputs and outputs (`qctn.tn.build`): the input vectors,
    then every gate tensor in circuit order, then the output vectors, each contracted into the running tensor."""
    ends = set(tn.inputs) | set(tn.outputs)
    if not tn.inputs or len(tn.inputs) != len(tn.outputs):
        raise ValueError("the gate-order plan needs a network with input and output tensors")
    order = list(tn.inputs) + [t for t in tn.tensors if t not in ends] + list(tn.outputs)
    steps, cur = [], order[0]
    for k, t in enumerate(order[1:]):
        steps.append((cur, t, f"g{k + 1}"))
        cur = f"g{k + 1}"
    return steps


def sizes(tn, steps, arrays, mods: dict) -> dict:
    """`bl_core.program_size` of a plan in both modes, keys prefixed by the mode; `<mode>_error` if it doesn't
    compile."""
    from qctn.execute import compile_plan

    out = {}
    for mode in MODES:
        try:
            p = compile_plan(tn, steps, hyper=(mode == "hyper"), arrays=arrays)
        except ValueError as e:
            out[f"{mode}_error"] = str(e).split(": ")[-1]
            continue
        out.update({f"{mode}_{k}": v for k, v in B.program_size(p, mods).items()})
    return out


# ---------------------------------------------------------------- plans (CPU)

def reference_picks() -> pd.DataFrame:
    """Per network of the reference set: MinFill's run and the fastest run of the seven that was timed
    (standard limits, Girvan-Newman within 30 s), from the reference session."""
    r = pd.read_csv(R / "bl_res_plans.csv")
    rows = []
    for c, d in r.groupby("circuit", sort=False):
        d = d[d.time_limit.isna() | (d.time_limit == 10.0)]
        d = d[(d.generator != "gn") | ((d.status == "ok") & (d.planning_s <= 30.0))]
        ok = d[d.timing == "ok"].sort_values("mean")
        mf = d[d.generator == "mf"].iloc[0]
        b = ok.iloc[0] if len(ok) else None
        rows.append(dict(circuit=c, group=d.group.iloc[0], family=d.family.iloc[0], qubits=int(d.qubits.iloc[0]),
                         tensors=int(d.tensors.iloc[0]), mf_plan=mf.plan, mf_ran=mf.timing == "ok",
                         mf_s1=mf["mean"] if mf.timing == "ok" else np.nan, mf_planning_s=mf.planning_s,
                         best7_generator=b.generator if b is not None else "", best7_plan=b.plan if b is not None else "",
                         best7_limit=b.time_limit if b is not None else np.nan,
                         best7_s1=b["mean"] if b is not None else np.nan))
    return pd.DataFrame(rows)


def plan_id(circuit: str, generator: str, limit) -> str:
    return f"{circuit}/{generator}/{'-' if limit is None or (isinstance(limit, float) and math.isnan(limit)) else f'{limit:g}s'}/0"


def plans(a) -> None:
    from qctn.bench import Dataset, make, plan_hash, to_ssa
    from qctn.bench.provenance import code_version, host_class

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_generate import plan_cost

    ref = Dataset.load(REFERENCE)
    ref_plans = {p["id"]: p for p in ref.plans}
    ref_nets = {n["circuit"]: n for n in ref.networks}
    picks = reference_picks()
    picks = picks[picks.group.isin(["candidates, large steps", "frontier"])]
    if a.circuits:
        picks = picks[picks.circuit.isin(a.circuits.split(","))]
    circ = pd.read_csv(R / "bl_circuits.csv").set_index("circuit", drop=False)
    mods = B.models()
    nets, recs, steps_by_hash, rows = [], [], {}, []
    for r in picks.itertuples():
        row = circ.loc[r.circuit].to_dict()
        _, c, tn, arrays = B.network_of(row)
        net = ref_nets[r.circuit]
        leaves = list(tn.tensors)
        t0 = time.perf_counter()
        steps = gate_order_steps(tn)
        planning = time.perf_counter() - t0
        ssa = to_ssa(leaves, steps)
        h = plan_hash(net["hash"], ssa)
        size = sizes(tn, steps, arrays, mods)
        nets.append(net)
        steps_by_hash[h] = ssa
        recs.append(make("plan", id=plan_id(r.circuit, GENERATOR, None), hash=h, network=net["hash"],
                         circuit=r.circuit, generator=GENERATOR, generator_version=f"{LABEL}; {code_version()}",
                         seed=None, time_limit=None, repeat=0, planning_s=round(planning, 6), host=host_class(),
                         steps=None, n_steps=len(ssa), status="ok", fallback=False,
                         cost=plan_cost(tn, steps, arrays), meta=dict(extra_baseline=LABEL)))
        for what, gen, lim, ph in (("mf", "mf", None, r.mf_plan), ("best7", r.best7_generator, r.best7_limit, r.best7_plan)):
            pid = plan_id(r.circuit, gen, lim) if gen else None
            if pid and pid in ref_plans and all(p["id"] != pid for p in recs):
                p = ref_plans[pid]
                assert p["hash"] == ph, (pid, p["hash"], ph)
                recs.append(dict(p, steps=None))
                steps_by_hash[p["hash"]] = ref.steps_of(p)
        rows.append(dict(r._asdict(), plan=h, planning_s=planning, n_steps=len(ssa), **size))
        print(f"{r.circuit}: {len(ssa)} steps in {planning * 1e3:.1f} ms; hyper 2^{size.get('hyper_log2_max_el', float('nan')):.0f} "
              f"largest, {size.get('hyper_peak_copy_gb', float('nan')):.3g} GB, {size.get('hyper_pred_a_s', float('nan')):.3g} s; "
              f"dense {size.get('dense_peak_copy_gb', float('nan')):.3g} GB, {size.get('dense_pred_a_s', float('nan')):.3g} s",
              flush=True)
    df = pd.DataFrame(rows).drop(columns="Index")
    old = Dataset.load(a.dataset) if Path(a.dataset).exists() else Dataset()
    ds = Dataset(nets, recs, old.timings, steps_by_hash)
    problems = ds.validate()
    if problems:
        sys.exit("invalid dataset:\n" + "\n".join(problems[:20]))
    ds.save(a.dataset)
    # the block of each network and its predicted GPU seconds
    args = argparse.Namespace(cap=a.cap, min_repeats=5, max_repeats=50)
    mf_args = argparse.Namespace(cap=a.mf_cap, min_repeats=5, max_repeats=50)
    est = []
    for r in df.itertuples():
        s = 10.0
        if r.mf_ran:
            s += T.plan_seconds(r.mf_s1 / T.BIAS, mf_args)
        if r.best7_plan and r.best7_plan != r.mf_plan:
            s += T.plan_seconds(r.best7_s1 / T.BIAS, args)
        for mode in MODES:
            gb = getattr(r, f"{mode}_peak_copy_gb", np.nan)
            if gb <= a.max_gb:
                s += T.plan_seconds(getattr(r, f"{mode}_pred_a_s"), args)
        est.append(s)
    df["pred_block_s"] = est
    heap = [(0.0, k) for k in range(a.shards)]
    shard = {}
    for i in df.pred_block_s.sort_values(ascending=False).index:
        tot, k = heapq.heappop(heap)
        shard[i] = k
        heapq.heappush(heap, (tot + df.pred_block_s[i], k))
    df["shard"] = pd.Series(shard)
    df["label"] = LABEL
    df.to_csv(a.out, index=False)
    print(f"{LABEL}: {len(df)} networks, {len(recs)} plan records -> {a.dataset}, {a.out}")
    print("predicted GPU hours per shard:", (df.groupby("shard").pred_block_s.sum() / 3600).round(2).to_dict())


# ---------------------------------------------------------------- run (GPU)

def run_circuit(row: dict, g: dict, ds, by_id: dict, a, env: dict, counter: list[int], out_dir: Path, mods: dict,
                phase: str) -> dict:
    """One block. `phase` `hyper`: MinFill's plan, the fastest of the seven, the gate-order plan, in hyperindex
    mode. `dense`: the gate-order plan in dense mode (its own block, later in the same session)."""
    from qctn.bench import from_ssa, make, network_hash
    from qctn.bench.protocol import DTYPE, PROTOCOL
    from qctn.bench.provenance import device_state
    from qctn.execute import compile_plan

    t0 = time.time()
    _, _, tn, arrays = B.network_of(row)
    net = next(n for n in ds.networks if n["circuit"] == row["circuit"])
    if network_hash(tn, arrays) != net["hash"]:
        return dict(circuit=row["circuit"], error="network hash differs from the record's")
    leaves = list(tn.tensors)
    block = []
    if phase == "hyper":
        if g["mf_ran"]:
            block.append((plan_id(row["circuit"], "mf", None), "hyper", a.mf_cap))
        if g["best7_plan"] and g["best7_plan"] != g["mf_plan"]:
            block.append((plan_id(row["circuit"], g["best7_generator"], g["best7_limit"]), "hyper", a.cap))
    block.append((plan_id(row["circuit"], GENERATOR, None), phase, a.cap))
    rule = dict(PROTOCOL, warmup=1, rule="cap", min_repeats=a.min_repeats, max_repeats=a.max_repeats,
                max_run_s=a.max_run, max_gb=a.max_gb, timer="cuda_event" if a.backend == "cupy" else "perf_counter")
    state = device_state() if a.backend == "cupy" else {}
    part = out_dir / f"{row['circuit']}.{phase}.jsonl.part"
    with open(part, "w") as f:
        for k, (pid, mode, cap) in enumerate(block):
            p = by_id[pid]
            t1 = time.time()
            try:
                prog = compile_plan(tn, from_ssa(leaves, ds.steps_of(p)), hyper=(mode == "hyper"), arrays=arrays)
                size = B.program_size(prog, mods)
            except ValueError as e:
                prog, size = None, dict(error=str(e).split(": ")[-1])
            size["compile_s"] = round(time.time() - t1, 4)
            skip = T.skip_reason(size, a)
            keep = ("ops", "log2_flops", "max_rank", "log2_max_el", "peak_gb", "peak_copy_gb", "steps_beyond_grid",
                    "beyond_grid_share", "compile_s", "top_terms") + tuple(f"pred_{m}_s" for m in mods)
            rec = dict(plan=p["hash"], plan_id=pid, network=net["hash"], circuit=row["circuit"], role="plan",
                       control=None, mode=mode, dtype=DTYPE, backend=a.backend, versions=env["versions"],
                       device=env["device"]["model"], session=env["session"], position=counter[0], block_position=k,
                       node=env["node"], gpu_index=env["device"]["index"], calibration=env.get("calibration"),
                       program={x: size[x] for x in keep if x in size})
            counter[0] += 1
            if state:
                rec["device_state"] = state
            proto = dict(rule, cap_s=cap)
            if skip:
                rec.update(status=f"skipped: {skip}", times=[], warmup_times=[], result=None,
                           protocol=dict(proto, repeats=a.max_repeats))
            else:
                tm = T.time_by_rule(prog, arrays, argparse.Namespace(**dict(vars(a), cap=cap)))
                rec.update(status=tm.status, times=[round(t, 9) for t in tm.times],
                           warmup_times=[round(t, 9) for t in tm.warmup],
                           result=None if tm.result is None else [tm.result.real, tm.result.imag],
                           protocol=dict(proto, repeats=len(tm.times) if tm.status == "ok" else a.max_repeats))
            f.write(json.dumps(make("timing", **rec)) + "\n")
            f.flush()
            mean = float(np.mean(rec["times"])) if rec["times"] else float("nan")
            print(f"{time.strftime('%H:%M:%S')} {pid} {mode}: {rec['status'][:50]}, {len(rec['times'])} repeats, mean "
                  f"{mean:.4g} s, predicted {size.get('pred_a_s', float('nan')):.4g} s, "
                  f"{size.get('peak_copy_gb', float('nan')):.3g} GB, result {rec['result']}", flush=True)
    part.rename(out_dir / f"{row['circuit']}.{phase}.jsonl")
    return dict(circuit=row["circuit"], phase=phase, seconds=round(time.time() - t0, 1),
                load1=round(os.getloadavg()[0], 2))


def run(a) -> None:
    from qctn.bench import Dataset
    from qctn.bench.provenance import device, device_state, library_versions, node_name

    from p4full_timing import node_snapshot

    gpu = a.backend == "cupy"
    state0 = device_state() if gpu else {}
    ds = Dataset.load(a.dataset)
    by_id = {p["id"]: p for p in ds.plans}
    table = pd.read_csv(a.plans_file)
    table["best7_plan"] = table.best7_plan.fillna("")
    table["best7_generator"] = table.best7_generator.fillna("")
    circ = pd.read_csv(R / "bl_circuits.csv").set_index("circuit", drop=False)
    k = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    mine = table[table.circuit.isin(a.circuits.split(","))] if a.circuits else \
        table[table["shard"] == k].sort_values("pred_block_s", ascending=False)
    mine = mine[~mine.circuit.isin(a.skip.split(","))]
    job = os.environ.get("SLURM_JOB_ID") or f"local{os.getpid()}"
    env = dict(session=f"{a.session}-{job}", node=node_name(), versions=library_versions(a.backend),
               device=device(a.backend), slurm_job=os.environ.get("SLURM_JOB_ID"), device_state_start=state0,
               cpus=len(os.sched_getaffinity(0)), load_start=[round(x, 2) for x in os.getloadavg()])
    out = Path(a.out)
    tdir = out / "timings" / a.session
    for d in (tdir, out / "tasks", out / "cal"):
        d.mkdir(parents=True, exist_ok=True)
    info = dict(shard=k, args=vars(a), env=env, start=node_snapshot(env["node"]) if gpu else None, circuits=[])
    task_file = out / "tasks" / f"{env['session']}_shard{max(k, 0):03d}.json"
    task_file.write_text(json.dumps(info, indent=1))
    print(json.dumps(env), flush=True)
    if state0.get("others") and not a.allow_shared:
        sys.exit(f"{env['node']}: {state0['others']} other process(es) on the GPU; not timing on a shared device")
    mods = B.models()
    t0 = time.time()
    if a.calibrate:
        from qctn.cost import calibration as C
        from qctn.cost.__main__ import QUICK

        m = C.measure(a.backend, progress=lambda s: print(s, flush=True), **QUICK)
        mods["here"] = C.fit(m)
        mods["here"].save(out / "cal" / f"{env['session']}.json")
        env["calibration"] = f"results/bl_cal/{env['session']}.json"
        info["calibration_s"] = m["seconds"]
    counter = [0]
    # Priority if the time runs out: the reference networks in hyperindex mode, then the frontier networks,
    # then the dense blocks. No new block starts after the deadline; a rerun picks up what is left.
    ref = mine[mine.group != "frontier"].to_dict("records")
    frontier = mine[mine.group == "frontier"].to_dict("records")
    dense = [g for g in ref + frontier if g["qubits"] <= a.dense_max_qubits]
    for g, phase in [(g, "hyper") for g in ref + frontier] + [(g, "dense") for g in dense]:
        if (tdir / f"{g['circuit']}.{phase}.jsonl").exists():
            continue
        if a.deadline is not None and time.time() - t0 > a.deadline:
            info.setdefault("not_started", []).append(f"{g['circuit']} {phase}")
            continue
        info["circuits"].append(run_circuit(circ.loc[g["circuit"]].to_dict(), g, ds, by_id, a, env, counter, tdir,
                                            mods, phase))
        task_file.write_text(json.dumps(info, indent=1))
    env["load_end"] = [round(x, 2) for x in os.getloadavg()]
    info.update(end=node_snapshot(env["node"]) if gpu else None, seconds=round(time.time() - t0, 1))
    task_file.write_text(json.dumps(info, indent=1))
    print(f"{env['session']} shard {k}: {len(info['circuits'])} circuits in {info['seconds']} s", flush=True)


# ---------------------------------------------------------------- profile (GPU)

def profile(a) -> None:
    """One run of the gate-order plan with a synchronisation after every step, per network and mode: the
    measured seconds of each kind of step next to the model's (`results/bl_gate_order_profile.csv`). A kind is
    the route, the term that dominates the prediction, and the number of axes of the largest operand."""
    import cupy as xp

    from qctn.bench import Dataset, from_ssa
    from qctn.bench.provenance import device_state, node_name
    from qctn.cost.steps import program_steps
    from qctn.cost.terms import path
    from qctn.execute import compile_plan
    from qctn.execute.executor import prepare

    if device_state().get("others"):
        sys.exit("another process is on the GPU; not timing here")
    ds = Dataset.load(a.dataset)
    by_id = {p["id"]: p for p in ds.plans}
    circ = pd.read_csv(R / "bl_circuits.csv").set_index("circuit", drop=False)
    model = B.models()["a"]
    pool = xp.get_default_memory_pool()
    dev = xp.cuda.Device()
    rows = []
    for c in a.circuits.split(","):
        _, _, tn, arrays = B.network_of(circ.loc[c].to_dict())
        steps = from_ssa(list(tn.tensors), ds.steps_of(by_id[plan_id(c, GENERATOR, None)]))
        for mode in MODES:
            prog = compile_plan(tn, steps, hyper=(mode == "hyper"), arrays=arrays)
            st = program_steps(prog, "cupy")
            pred = model.predict_steps(st)
            t = np.zeros(len(prog.ops))
            for _ in range(2):  # the first pass warms the kernels and the pool
                leaves = prepare(prog, arrays, xp, np.complex64)
                slots = list(leaves) + [None] * len(prog.ops)
                dev.synchronize()
                for k, op in enumerate(prog.ops):
                    t0 = time.perf_counter()
                    if mode == "hyper":
                        slots[op.c] = xp.einsum(op.eq, slots[op.a], slots[op.b])
                    else:
                        slots[op.c] = xp.tensordot(slots[op.a], slots[op.b], axes=op.axes)
                    dev.synchronize()
                    t[k] = time.perf_counter() - t0
                    for x in (op.a, op.b):
                        if x >= len(leaves):
                            slots[x] = None
                del slots, leaves
            pool.free_all_blocks()
            kinds: dict[tuple, list] = {}
            for k, s_ in enumerate(st):
                terms = {key: h + w for key, (h, w) in model.step_terms(s_).items()}
                top = max(terms, key=terms.get)
                axes = max(len(s_.a), len(s_.b), len(s_.c))
                kinds.setdefault((path(s_, "cupy"), top, axes), []).append((t[k], pred.host[k] + pred.device[k]))
            for (route, top, axes), v in kinds.items():
                m = np.array(v)
                rows.append(dict(label=LABEL, circuit=c, mode=mode, node=node_name(), route=route, top_term=top,
                                 axes=axes, steps=len(v), measured_s=m[:, 0].sum(), predicted_s=m[:, 1].sum(),
                                 measured_per_step_us=1e6 * m[:, 0].mean(), predicted_per_step_us=1e6 * m[:, 1].mean()))
            print(f"{time.strftime('%H:%M:%S')} {c} {mode}: {t.sum():.3f} s with a synchronisation per step, "
                  f"model {pred.seconds:.3f} s", flush=True)
    df = pd.DataFrame(rows)
    df["predicted_over_measured"] = df.predicted_s / df.measured_s
    df.to_csv(a.out, index=False)
    print(df.sort_values(["circuit", "mode", "measured_s"], ascending=[True, True, False]).round(4).to_string())


# ---------------------------------------------------------------- collect

def collect(a) -> None:
    from qctn.bench import Dataset, read_jsonl, stats, write_jsonl

    ds = Dataset.load(a.dataset)
    plan = {p["id"]: p for p in ds.plans}
    timings, srows = [], []
    for raw in map(Path, a.raw):
        for f in sorted(raw.glob("timings/*/*.jsonl")):
            timings += read_jsonl(f)
        for f in sorted(raw.glob("cal/*.json")):
            (R / "bl_cal").mkdir(exist_ok=True)
            shutil.copy(f, R / "bl_cal" / f.name)
        for f in sorted(raw.glob("tasks/*.json")):
            i = json.loads(f.read_text())
            e = i["env"]
            srows.append(dict(session=e["session"], shard=i["shard"], node=e["node"], gpu_index=e["device"]["index"],
                              job=e.get("slurm_job"), circuits=len(i["circuits"]), seconds=i.get("seconds"),
                              cpus=e.get("cpus"), load1_start=(e.get("load_start") or [None])[0],
                              load1_end=(e.get("load_end") or [None])[0],
                              load1_blocks_median=float(np.median([c["load1"] for c in i["circuits"] if "load1" in c]))
                              if any("load1" in c for c in i["circuits"]) else None,
                              not_started=len(i.get("not_started") or []),
                              gpu_mem_start=((i.get("start") or {}).get("gpus") or [{}])[0].get("memory.used"),
                              node_jobs_start=len((i.get("start") or {}).get("node_jobs") or []),
                              node_jobs_end=len((i.get("end") or {}).get("node_jobs") or [])))
    timings.sort(key=lambda t: (t["session"], t["position"]))
    ds.timings = timings
    problems = ds.validate()
    if problems:
        sys.exit("invalid dataset:\n" + "\n".join(problems[:20]))
    write_jsonl(Path(a.dataset) / Dataset.FILES["timings"], timings)
    rows = []
    for t in timings:
        p = plan[t["plan_id"]]
        what = "gate_order" if p["generator"] == GENERATOR else "mf" if p["generator"] == "mf" else "best7"
        rows.append(dict(session=t["session"].split("-")[0], session_id=t["session"], node=t["node"],
                         gpu_index=t["gpu_index"], position=t["position"], block_position=t["block_position"],
                         circuit=t["circuit"], what=what, generator=p["generator"], time_limit=p["time_limit"],
                         mode=t["mode"], plan=t["plan"], status=t["status"].split(":")[0], status_text=t["status"],
                         warmup_s=(t["warmup_times"] or [None])[0], **stats(t["times"]),
                         result_re=(t["result"] or [None, None])[0], result_im=(t["result"] or [None, None])[1],
                         **t["program"]))
    df = pd.DataFrame(rows)
    df.to_csv(R / "bl_gate_order_timings.csv", index=False)
    pd.DataFrame(srows).to_csv(R / "bl_gate_order_sessions.csv", index=False)
    print(f"{LABEL}: {len(timings)} timing records -> {a.dataset}")
    print(df.groupby(["session", "what", "mode"]).status.value_counts().unstack(fill_value=0).to_string())
    print("GPU hours:", round(sum(s["seconds"] or 0 for s in srows) / 3600, 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=LABEL)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plans", "run", "collect", "analyze", "profile"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", default=str(DATASET))
    for name in ("plans", "run"):
        p = sub.choices[name]
        p.add_argument("--circuits", default="", help="these networks only")
        p.add_argument("--max-gb", type=float, default=B.CARD_GB)
        p.add_argument("--cap", type=float, default=120.0, help="measured seconds per plan")
        p.add_argument("--mf-cap", type=float, default=120.0, help="the same for MinFill's plan")
    p = sub.choices["plans"]
    p.add_argument("--out", default=str(R / "bl_gate_order_plans.csv"))
    p.add_argument("--shards", type=int, default=4)
    p = sub.choices["run"]
    p.add_argument("--out", required=True)
    p.add_argument("--session", default="g1")
    p.add_argument("--shard", type=int, default=None)
    p.add_argument("--plans-file", default=str(R / "bl_gate_order_plans.csv"))
    p.add_argument("--max-run", type=float, default=60.0)
    p.add_argument("--min-repeats", type=int, default=5)
    p.add_argument("--max-repeats", type=int, default=50)
    p.add_argument("--backend", default="cupy")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--allow-shared", action="store_true")
    p.add_argument("--deadline", type=float, default=None, help="no new network after this many seconds")
    p.add_argument("--dense-max-qubits", type=int, default=1000, help="the dense block only up to this many qubits")
    p.add_argument("--skip", default="", help="networks left out (timed in another session)")
    sub.choices["collect"].add_argument("--raw", nargs="+", required=True)
    sub.choices["profile"].add_argument("--circuits", required=True)
    sub.choices["profile"].add_argument("--out", default=str(R / "bl_gate_order_profile.csv"))
    a = ap.parse_args(argv)
    if a.cmd == "analyze":
        import bl_gate_order_analyze

        return bl_gate_order_analyze.main(a)
    {"plans": plans, "run": run, "collect": collect, "profile": profile}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
