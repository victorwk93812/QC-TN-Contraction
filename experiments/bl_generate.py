"""Larger circuits: the seven generators on the candidate networks, with measured planning times.

    # CPU, once: the networks and their shards, from the size list's candidates
    PYTHONPATH=src .venv/bin/python experiments/bl_generate.py circuits [--shards 8]
    # compute nodes, one Slurm array task per shard (scripts/slurm/bl_generate.sbatch)
    PYTHONPATH=src .venv/bin/python experiments/bl_generate.py run --shard K --out results/raw/bl/gen1
    # afterwards: one row per generator run, with the plan's size and predicted run time
    PYTHONPATH=src .venv/bin/python experiments/bl_generate.py collect --raw results/raw/bl/gen1

The same procedure and records as the open benchmark (`experiments/bench_generate.py`, `qctn.bench`): per
network, one generator run after another in one process,

    mf, gn, minfill_mrs (10 s), minfillbg_mrs (10 s), then fc, tamaki, jdrasil at each of --limits (10, 1 s)

with two differences. The 0.1 s limit is left out (settled: the Java solvers return MinFill's plan there). And
Girvan-Newman runs in a child process that is stopped after `--gn-limit` seconds: a stopped run is a plan
record without a plan, status `skipped: gn stopped after <limit> s`, with the seconds it was given as
`planning_s`, since they were spent.

Next to each plan record's file, `<out>/sizes/<circuit>.jsonl` has one line per distinct plan with what
`bl_core.plan_size` gives (hyperindex form): flops, live tensors by the executor's count and with CuPy's
operand copies, predicted seconds with the two V100 calibrations. That is not part of the planning time.

`collect` writes `results/bl_planning.csv` (one row per run) and, with `--dataset`, the network and plan
records as a benchmark dataset.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402
from bench_generate import ANYTIME, FIXED, flat, network_of, network_record, plan_cost, plan_id  # noqa: E402

RESULTS = B.RESULTS


def circuits(a) -> None:
    c = pd.read_csv(a.candidates)
    if a.roles:
        c = c[c.role.isin(a.roles.split(","))]
    df = pd.DataFrame(dict(circuit=c.circuit, aliases="", family=c.family, source=c.source,
                           tensors=c.tensors, sample=False, pred_mf_s=c.pred_a_s.round(3)))
    df = df.sort_values("tensors", ascending=False).reset_index(drop=True)
    df["gen_shard"] = [i % a.shards for i in range(len(df))]  # the large networks spread over the shards
    df.to_csv(a.out, index=False)
    print(f"{len(df)} networks in {a.shards} shards -> {a.out}")
    print(df.groupby("family").tensors.agg(["count", "min", "max"]).to_string())


def _gn_child(conn, tn, lg) -> None:
    from qctn.plans.generators import generate

    try:
        conn.send(("ok", generate(tn, "gn", lg=lg)))
    except Exception as e:  # noqa: BLE001
        conn.send(("error", f"{type(e).__name__}: {e}"))


def generate_gn(tn, lg, limit: float):
    """Girvan-Newman in a child process, stopped after `limit` seconds. Returns ("ok", GeneratedPlan),
    ("stopped", seconds) or ("error", text)."""
    ctx = mp.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)
    t0 = time.time()
    p = ctx.Process(target=_gn_child, args=(send, tn, lg))
    p.start()
    send.close()
    try:
        if recv.poll(limit):
            out = recv.recv()
            p.join()
            return out
        p.terminate()
        p.join(5)
        if p.is_alive():
            p.kill()
            p.join()
        return ("stopped", time.time() - t0)
    finally:
        recv.close()


def run_circuit(row, a, out: Path, mods: dict) -> dict:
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
    sizes: dict[str, dict] = {}
    runs = [(g, lim) for g, lim in FIXED] + [(g, lim) for lim in a.limit_list for g in ANYTIME]
    for k, (gen, lim) in enumerate(runs):
        base = dict(id=plan_id(row["circuit"], gen, lim, 0), network=net["hash"], circuit=row["circuit"],
                    generator=gen, generator_version=generator_version(gen), seed=effective_seed(gen),
                    time_limit=lim, repeat=0, host=host)
        meta = dict(order=k, line_graph_s=round(lg_s, 4), load1=round(os.getloadavg()[0], 2))
        none = dict(hash=None, steps=None, n_steps=None)
        try:
            if gen == "gn":
                meta["gn_limit_s"] = a.gn_limit
                kind, g = generate_gn(tn, lg, a.gn_limit)
                if kind == "stopped":
                    records.append(make("plan", **base, **none, planning_s=round(g, 2),
                                        status=f"skipped: gn stopped after {a.gn_limit:g} s", meta=meta))
                    print(f"{time.strftime('%H:%M:%S')} {base['id']}: stopped after {g:.0f} s", flush=True)
                    continue
                if kind == "error":
                    raise RuntimeError(g)
            else:
                g = generate(tn, gen, time_limit=lim if lim is not None else 10.0, lg=lg)
        except Exception as e:  # noqa: BLE001 - recorded; the other generators go on
            records.append(make("plan", **base, **none, planning_s=None,
                                status=f"error: {type(e).__name__}: {e}"[:300], meta=meta))
            continue
        ssa = to_ssa(leaves, g.steps)
        h = plan_hash(net["hash"], ssa)
        if h not in costs:
            costs[h] = plan_cost(tn, g.steps, arrays)
            sizes[h] = dict(hash=h, circuit=row["circuit"], **B.plan_size(tn, g.steps, arrays, mods))
        meta.update(g.meta, width=g.width)
        records.append(make("plan", **base, hash=h, planning_s=round(g.elapsed, 4), steps=ssa, n_steps=len(ssa),
                            status="ok", fallback=bool(g.fallback), cost=costs[h], meta=meta))
        s = sizes[h]
        print(f"{time.strftime('%H:%M:%S')} {base['id']}: {g.elapsed:.2f} s, {h}"
              f"{' fallback' if g.fallback else ''}, "
              + (s["error"] if "error" in s else f"2^{s['log2_flops']:.1f} flops, {s['peak_copy_gb']:.3g} GB, "
                                                 f"{s['pred_a_s']:.3g} s"), flush=True)
    (out / "sizes").mkdir(exist_ok=True)
    (out / "sizes" / f"{row['circuit']}.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sizes.values()))
    part = out / "plans" / f"{row['circuit']}.jsonl.part"
    write_jsonl(part, records)
    part.rename(out / "plans" / f"{row['circuit']}.jsonl")
    return dict(circuit=row["circuit"], runs=len(runs), distinct=len(costs), seconds=round(time.time() - t0, 1))


def run(a) -> None:
    from qctn.bench.provenance import code_version, host_class, node_name

    out = Path(a.out)
    for d in ("plans", "tasks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    k = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    df = pd.read_csv(a.circuits_file)
    mine = df[df.circuit.isin(a.circuits.split(","))] if a.circuits else df[df.gen_shard == k]
    a.limit_list = [float(x) for x in a.limits.split(",")]
    job = os.environ.get("SLURM_JOB_ID") or "local"
    info = dict(shard=k, args=dict(vars(a)), host=host_class(), node=node_name(), job=job, code=code_version(),
                threads={v: os.environ.get(v) for v in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS")},
                load_start=os.getloadavg(), circuits=[], skipped_done=[])
    task_file = out / "tasks" / f"shard{max(k, 0):03d}_{job}_{os.getpid()}.json"
    mods = B.models()
    t0 = time.time()
    for row in mine.to_dict("records"):
        if (out / "plans" / f"{row['circuit']}.jsonl").exists():
            info["skipped_done"].append(row["circuit"])
            continue
        info["circuits"].append(run_circuit(row, a, out, mods))
        task_file.write_text(json.dumps(info, indent=1))
    info.update(seconds=round(time.time() - t0, 1), load_end=os.getloadavg())
    task_file.write_text(json.dumps(info, indent=1))
    print(f"shard {k}: {len(info['circuits'])} circuits in {info['seconds']} s", flush=True)


def collect(a) -> None:
    from qctn.bench import Dataset, read_jsonl

    nets, plans, steps, sizes, nodes = [], [], {}, {}, {}
    for raw in map(Path, a.raw):
        for f in sorted((raw / "tasks").glob("*.json")):
            i = json.loads(f.read_text())
            nodes.update({c["circuit"]: i["node"] for c in i["circuits"]})
        for f in sorted((raw / "plans").glob("*.jsonl")):
            for r in read_jsonl(f):
                if r["record"] == "network":
                    nets.append(r)
                else:
                    if r["steps"] is not None:
                        steps.setdefault(r["hash"], r["steps"])
                        r = dict(r, steps=None)
                    plans.append(r)
        for f in sorted((raw / "sizes").glob("*.jsonl")):
            for line in f.read_text().splitlines():
                s = json.loads(line)
                sizes[s["hash"]] = s
    if a.dataset:
        old = Dataset.load(a.dataset) if Path(a.dataset).exists() else Dataset()
        ds = Dataset(nets, plans, old.timings, steps)  # timings collected earlier stay
        problems = ds.validate()
        if problems:
            sys.exit("invalid dataset:\n" + "\n".join(problems[:20]))
        ds.save(a.dataset)
    fam = {n["circuit"]: (n["family"], n["tensors"], n.get("qubits")) for n in nets}
    rows = []
    for p in plans:
        s = sizes.get(p["hash"], {})
        m = p.get("meta") or {}
        rows.append(dict(circuit=p["circuit"], family=fam[p["circuit"]][0], tensors=fam[p["circuit"]][1],
                         qubits=fam[p["circuit"]][2], generator=p["generator"], time_limit=p["time_limit"],
                         planning_s=p["planning_s"], status=p["status"], fallback=p.get("fallback"),
                         unparseable=m.get("unparseable"), plan=p["hash"], width=m.get("width"),
                         load1=m.get("load1"), node=nodes.get(p["circuit"]),
                         **{k: s.get(k) for k in ("ops", "log2_flops", "peak_gb", "peak_copy_gb", "pred_a_s",
                                                  "pred_b_s", "beyond_grid_share", "error")}))
    df = pd.DataFrame(rows)
    df["fit"] = "none"
    has = df.plan.notna()
    df.loc[has, "fit"] = [B.fit_class({"error": e} if isinstance(e, str) else {"peak_copy_gb": g}, a.limit_gb)
                          for e, g in zip(df.error[has], df.peak_copy_gb[has])]
    df.to_csv(a.out, index=False)
    print(f"{len(nets)} networks, {len(df)} runs, {len(steps)} distinct plans -> {a.out}")
    print(df.groupby(["generator", "time_limit"], dropna=False).agg(
        runs=("circuit", "size"), fits=("fit", lambda x: int((x == "fits").sum())),
        fallback=("fallback", lambda x: int(x.fillna(False).astype(bool).sum())),
        median_s=("planning_s", "median"), max_s=("planning_s", "max")).round(2).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("circuits")
    p.add_argument("--candidates", default=str(RESULTS / "bl_candidates.csv"))
    p.add_argument("--out", default=str(RESULTS / "bl_circuits.csv"))
    p.add_argument("--roles", default="", help="only these roles of the candidates file (comma-separated)")
    p.add_argument("--shards", type=int, default=8)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=None, help="default: $SLURM_ARRAY_TASK_ID")
    p.add_argument("--circuits", default="", help="these circuits instead of a shard")
    p.add_argument("--circuits-file", default=str(RESULTS / "bl_circuits.csv"))
    p.add_argument("--limits", default="10,1", help="seconds before the anytime solvers are stopped")
    p.add_argument("--gn-limit", type=float, default=900.0, help="seconds before Girvan-Newman is stopped")
    p = sub.add_parser("collect")
    p.add_argument("--raw", nargs="+", required=True)
    p.add_argument("--out", default=str(RESULTS / "bl_planning.csv"))
    p.add_argument("--dataset", default="", help="also write the records as a benchmark dataset here")
    p.add_argument("--limit-gb", type=float, default=B.FIT_GB)
    a = ap.parse_args(argv)
    {"circuits": circuits, "run": run, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    sys.exit(main())
