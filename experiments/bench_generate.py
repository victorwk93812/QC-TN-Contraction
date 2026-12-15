"""Benchmark, step 1: our seven generators on every circuit's network, with measured planning times.

    # once, on the login node: the networks, the sample and the shards
    PYTHONPATH=src .venv/bin/python experiments/bench_generate.py circuits [--shards 20] [--sample 40]
    # on compute nodes, one Slurm array task per shard (scripts/slurm/bench_generate.sbatch)
    PYTHONPATH=src .venv/bin/python experiments/bench_generate.py run --shard K --out results/raw/bench/gen1
    # afterwards: network and plan records of the dataset
    PYTHONPATH=src .venv/bin/python experiments/bench_generate.py collect --raw results/raw/bench/gen1

`circuits` writes `results/bench_circuits.csv`: one row per network. The networks are the canonical ones of
phase 3 (`results/p3_generators_all.csv`, choice `canonical`: `qctn.catalog.candidates(name)[0]` for every
circuit name with a plan of the seven generators), 254 networks for 257 names; names that share a network are
aliases. RQC networks are built with the catalog's default seed. Column `sample` marks a sample spread over
families and sizes (evenly spaced by size within a family, among the circuits whose MinFill plan ran in the
phase 4 full run); it is used for the repeated generator runs here and, in `bench_time.py`, for the dense
mode, the second session and the re-timed duplicates.

`run` does, for each circuit of its shard, one generator run after another in one process:

    mf, gn, minfill_mrs (10 s), minfillbg_mrs (10 s), then fc, tamaki, jdrasil at each of --limits (10, 1, 0.1 s)

and on sampled circuits the three anytime solvers `--repeats` - 1 more times at each limit. Every run is one
`plan` record (`qctn.bench`): seed, time limit, planning seconds (`generate`'s wall time: from the bond graph to
the step list), host class, the steps in SSA form, and in `meta` what the solver did (its own seconds, whether
it was stopped, return code, MinFill fallback, tree-decomposition width, the node's load average before the
run, the time to build the bond graph, the run's place in the sequence). `cost` holds the compiled size of the
plan in both executor modes (not part of the planning time). Girvan-Newman is skipped above
`--gn-max-tensors` (O(m^2 n)). Output: `<out>/plans/<circuit>.jsonl` (the network record, then the plan
records), written as `.part` and renamed when the circuit is complete, so a rerun skips finished circuits;
`<out>/tasks/` has one JSON file per task.

`collect` writes `results/bench_v1/networks.jsonl`, `plans.jsonl` (steps by hash) and `steps.jsonl.gz`, and
`results/bench_generation.csv` (the plan records without steps, one row each).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATASET = RESULTS / "bench_v1"
FIXED = (("mf", None), ("gn", None), ("minfill_mrs", 10.0), ("minfillbg_mrs", 10.0))
ANYTIME = ("fc", "tamaki", "jdrasil")
ITEMSIZE = 8  # complex64


def plan_id(circuit: str, generator: str, limit: float | None, repeat: int) -> str:
    return f"{circuit}/{generator}/{'-' if limit is None else f'{limit:g}s'}/{repeat}"


# ---------------------------------------------------------------- circuits

def pick_sample(df: pd.DataFrame, n: int) -> set[str]:
    """About `n` circuits: per family a share proportional to its size (at least 1, at least 2 if it has 4 or
    more), evenly spaced over the family's circuits sorted by tensor count. Only `eligible` rows."""
    el = df[df.eligible].sort_values(["tensors", "circuit"])
    fam = el.groupby("family").size()
    quota = {f: min(k, max(2 if k >= 4 else 1, round(n * k / len(el)))) for f, k in fam.items()}
    out = set()
    for f, q in quota.items():
        names = el[el.family == f].circuit.tolist()
        idx = sorted({round(i * (len(names) - 1) / max(q - 1, 1)) for i in range(q)}) if q > 1 else [len(names) // 2]
        out |= {names[i] for i in idx}
    return out


def circuits(a) -> None:
    from qctn.catalog import candidates

    g = pd.read_csv(RESULTS / "p3_generators_all.csv")
    g = g[g.choice == "canonical"]
    t = pd.read_csv(RESULTS / "p4full_timing.csv")
    mf_ok = set(t[(t["mode"] == "hyper") & (t.generator == "mf") & (t.status == "ok")].circuit)
    plan_s = g.groupby("network").ours_elapsed_s.sum()
    rows = []
    for label, d in g.groupby("network", sort=False):
        # the name the network goes by: one whose catalog entry has no anomaly note (GROVER_5, not GROVER_6)
        names = sorted(set(d.circuit), key=lambda n: (bool(candidates(n)[0].note), n))
        c = candidates(names[0])[0]
        assert c.label() == label, (label, c.label())
        rows.append(dict(circuit=names[0], aliases=";".join(names[1:]), family=c.family, source=label,
                         seed=c.seed, tensors=int(d.tensors.iloc[0]), eligible=any(n in mf_ok for n in names),
                         p3_planning_s=round(float(plan_s[label]), 1)))
    df = pd.DataFrame(rows).sort_values(["family", "tensors", "circuit"]).reset_index(drop=True)
    df["seed"] = df.seed.astype("Int64")
    sample = pick_sample(df, a.sample)
    df["sample"] = df.circuit.isin(sample)
    # predicted seconds of a task: phase 3's planning time, the two shorter limits, the sample's extra runs
    extra = 3 * (1.3 + 2.3) + 2
    pred = df.p3_planning_s + extra + df["sample"] * 2 * (3 * 11.5 + extra)
    heap = [(0.0, k) for k in range(a.shards)]
    shard = {}
    for i in pred.sort_values(ascending=False).index:
        tot, k = heapq.heappop(heap)
        shard[i] = k
        heapq.heappush(heap, (tot + pred[i], k))
    df["gen_shard"] = pd.Series(shard)
    df["pred_gen_s"] = pred.round(1)
    df.drop(columns="eligible").to_csv(RESULTS / "bench_circuits.csv", index=False)
    print(f"{len(df)} networks, {int(df['sample'].sum())} sampled; predicted task seconds:")
    print(df.groupby("gen_shard").pred_gen_s.sum().describe().to_string())
    print(df[df["sample"]].groupby("family").tensors.agg(["count", "min", "max"]).to_string())


# ---------------------------------------------------------------- run (CPU)

def network_of(row) -> tuple:
    """(candidate, circuit, network, leaf arrays) of a `bench_circuits.csv` row, with the label checked."""
    from qctn.catalog import candidates
    from qctn.execute import leaf_arrays
    from qctn.tn import build

    c = candidates(row["circuit"])[0]
    if c.label() != row["source"]:
        raise RuntimeError(f"{row['circuit']}: catalog gives {c.label()!r}, the table says {row['source']!r}")
    circ = c.build()
    tn = build(circ)
    return c, circ, tn, leaf_arrays(circ, tn)


def network_record(row, c, circ, tn, arrays, bonds: int | None = None) -> dict:
    from qctn.bench import make, network_hash
    from qctn.bench.provenance import builder_version

    aliases = [x for x in str(row.get("aliases") or "").split(";") if x and x != "nan"]
    return make("network", hash=network_hash(tn, arrays), circuit=row["circuit"], aliases=aliases, family=c.family,
                source=c.label(), params={k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                                          for k, v in c.params.items()},
                seed=c.seed, builder=builder_version(), tensors=len(tn.tensors), qubits=circ.n_qubits,
                **({} if bonds is None else {"bonds": bonds}))


def plan_cost(tn, steps, arrays) -> dict:
    """Compiled size of a plan per mode, or the reason it doesn't compile."""
    from qctn.execute import compile_plan

    out = {}
    for mode in ("hyper", "dense"):
        try:
            p = compile_plan(tn, steps, hyper=(mode == "hyper"), arrays=arrays)
        except Exception as e:  # noqa: BLE001 - e.g. more than 52 einsum labels
            out[mode] = dict(error=f"{type(e).__name__}: {e}")
            continue
        lf = math.log2(p.flops) if 0 < p.flops < math.inf else None
        gb = p.peak_bytes(ITEMSIZE) / 2**30
        out[mode] = dict(ops=len(p.ops), log2_flops=lf, max_rank=max(p.reduced_ranks, default=0),
                         log2_peak_gb=math.log2(gb) if gb > 0 else None)
    return out


def schedule(limits, repeats: int, sampled: bool, gn: bool) -> list[tuple[str, float | None, int]]:
    runs = [(g, lim, 0) for g, lim in FIXED if g != "gn" or gn]
    runs += [(g, lim, 0) for lim in limits for g in ANYTIME]
    if sampled:
        runs += [(g, lim, r) for r in range(1, repeats) for lim in limits for g in ANYTIME]
    return runs


def run_circuit(row, a, out_dir: Path) -> dict:
    from qctn.bench import make, plan_hash, to_ssa, write_jsonl
    from qctn.bench.provenance import effective_seed, generator_version, host_class
    from qctn.plans import qxtools as qx
    from qctn.plans.generators import generate

    t0 = time.time()
    c, circ, tn, arrays = network_of(row)
    t1 = time.time()
    lg = qx.line_graph(tn)
    lg_s = time.time() - t1
    net = network_record(row, c, circ, tn, arrays, bonds=len(lg.bonds))
    leaves = list(tn.tensors)
    host = host_class()
    records = [net]
    costs: dict[str, dict] = {}
    gn_ok = len(tn.tensors) <= a.gn_max_tensors
    runs = schedule(a.limit_list, a.repeats, bool(row["sample"]), True)
    for k, (gen, lim, rep) in enumerate(runs):
        base = dict(id=plan_id(row["circuit"], gen, lim, rep), network=net["hash"], circuit=row["circuit"],
                    generator=gen, generator_version=generator_version(gen), seed=effective_seed(gen),
                    time_limit=lim, repeat=rep, host=host)
        meta = dict(order=k, line_graph_s=round(lg_s, 4), load1=round(os.getloadavg()[0], 2))
        if gen == "gn" and not gn_ok:
            records.append(make("plan", **base, hash=None, planning_s=None, steps=None, n_steps=None,
                                status=f"skipped: gn above {a.gn_max_tensors} tensors", meta=meta))
            continue
        try:
            g = generate(tn, gen, time_limit=lim if lim is not None else 10.0, lg=lg)
        except Exception as e:  # noqa: BLE001 - recorded; the other generators go on
            records.append(make("plan", **base, hash=None, planning_s=None, steps=None, n_steps=None,
                                status=f"error: {type(e).__name__}: {e}", meta=meta))
            continue
        ssa = to_ssa(leaves, g.steps)
        h = plan_hash(net["hash"], ssa)
        if h not in costs:
            costs[h] = plan_cost(tn, g.steps, arrays)
        meta.update(g.meta, width=g.width)
        records.append(make("plan", **base, hash=h, planning_s=round(g.elapsed, 4), steps=ssa, n_steps=len(ssa),
                            status="ok", fallback=bool(g.fallback), cost=costs[h], meta=meta))
        print(f"{time.strftime('%H:%M:%S')} {base['id']}: {g.elapsed:.2f} s, {len(ssa)} steps, {h}"
              f"{' fallback' if g.fallback else ''}", flush=True)
    part = out_dir / f"{row['circuit']}.jsonl.part"
    write_jsonl(part, records)
    part.rename(out_dir / f"{row['circuit']}.jsonl")
    return dict(circuit=row["circuit"], runs=len(runs), distinct=len(costs), seconds=round(time.time() - t0, 1))


def run(a) -> None:
    from qctn.bench.provenance import code_version, host_class, node_name

    out = Path(a.out)
    (out / "plans").mkdir(parents=True, exist_ok=True)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    k = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    df = pd.read_csv(a.circuits_file)
    mine = df[df.gen_shard == k].sort_values("pred_gen_s", ascending=False)
    if a.circuits:
        mine = df[df.circuit.isin(a.circuits.split(","))]
    a.limit_list = [float(x) for x in a.limits.split(",")]
    job = os.environ.get("SLURM_JOB_ID") or "local"
    info = dict(shard=k, args={k_: v for k_, v in vars(a).items()}, host=host_class(), node=node_name(), job=job,
                code=code_version(), threads={v: os.environ.get(v) for v in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS")},
                load_start=os.getloadavg(), circuits=[], skipped_done=[])
    task_file = out / "tasks" / f"shard{max(k, 0):03d}_{job}_{os.getpid()}.json"
    t0 = time.time()
    for row in mine.to_dict("records"):
        if (out / "plans" / f"{row['circuit']}.jsonl").exists():
            info["skipped_done"].append(row["circuit"])
            continue
        info["circuits"].append(run_circuit(row, a, out / "plans"))
        task_file.write_text(json.dumps(info, indent=1))
    info.update(seconds=round(time.time() - t0, 1), load_end=os.getloadavg())
    task_file.write_text(json.dumps(info, indent=1))
    print(f"shard {k}: {len(info['circuits'])} circuits in {info['seconds']} s", flush=True)


# ---------------------------------------------------------------- collect

def flat(p: dict) -> dict:
    """A plan record as one table row (no steps)."""
    row = {k: v for k, v in p.items() if k not in ("steps", "meta", "cost", "record", "format")}
    for m, c in (p.get("cost") or {}).items():
        row.update({f"{m}_{k}": v for k, v in c.items()})
    row.update({f"meta_{k}": v for k, v in (p.get("meta") or {}).items()})
    return row


def collect(a) -> None:
    from qctn.bench import Dataset, read_jsonl

    raw = Path(a.raw)
    order = pd.read_csv(a.circuits_file).circuit.tolist()
    nets, plans, steps = [], [], {}
    missing = []
    for c in order:
        f = raw / "plans" / f"{c}.jsonl"
        if not f.exists():
            missing.append(c)
            continue
        for r in read_jsonl(f):
            if r["record"] == "network":
                nets.append(r)
            else:
                if r["steps"] is not None:
                    steps.setdefault(r["hash"], r["steps"])
                    r = dict(r, steps=None)
                plans.append(r)
    out = Path(a.out)
    old = Dataset.load(out) if out.exists() else Dataset()
    ds = Dataset(nets, plans, old.timings, steps)
    problems = ds.validate()
    if problems:
        sys.exit("invalid dataset:\n" + "\n".join(problems[:20]))
    ds.save(out)
    pd.DataFrame([flat(p) for p in plans]).to_csv(RESULTS / "bench_generation.csv", index=False)
    print(f"{len(nets)} networks, {len(plans)} plan records, {len(steps)} distinct plans -> {out}"
          + (f"; no output for {len(missing)} circuits: {missing[:5]}" if missing else ""))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("circuits")
    p.add_argument("--shards", type=int, default=20)
    p.add_argument("--sample", type=int, default=40)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=None, help="default: $SLURM_ARRAY_TASK_ID")
    p.add_argument("--circuits", default="", help="these circuits instead of a shard")
    p.add_argument("--circuits-file", default=str(RESULTS / "bench_circuits.csv"))
    p.add_argument("--limits", default="10,1,0.1", help="seconds before the anytime solvers are stopped")
    p.add_argument("--repeats", type=int, default=3, help="runs of each anytime solver on sampled circuits")
    p.add_argument("--gn-max-tensors", type=int, default=11000)
    p = sub.add_parser("collect")
    p.add_argument("--raw", required=True)
    p.add_argument("--out", default=str(DATASET))
    p.add_argument("--circuits-file", default=str(RESULTS / "bench_circuits.csv"))
    a = ap.parse_args(argv)
    {"circuits": circuits, "run": run, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    sys.exit(main())
