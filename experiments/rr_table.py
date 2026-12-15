"""Residual ranker, step 1 (CPU): what the cost model and the paper's features say about every benchmark plan.

    PYTHONPATH=src .venv/bin/python experiments/rr_table.py bench [--jobs 8] [--out results/raw/rr/table]
    PYTHONPATH=src .venv/bin/python experiments/rr_table.py release
    PYTHONPATH=src .venv/bin/python experiments/rr_table.py collect [--cal results/cm_cal_v100_a.json ...]

`bench`: for each network of the open benchmark (`results/bench_v1`, `results/bench_circuits.csv`), rebuild the
network (hash checked against the record), compute its features (`qctn.rank.select.network_inputs`), and for
each distinct plan of repeat 0 compile it (hyperindex form; dense form too where the circuit has a dense block),
list its steps and store them with the paper's 18 features and the seconds each of these took. One file per
circuit in `--out` (gitignored); a rerun skips finished circuits.

`collect`: prices the stored steps with each calibration and writes

- `results/rr_plans.csv`     one row per distinct plan and mode: compiled size, the cost model's prediction and
                             its description of the plan (`qctn.rank.residual.cost_inputs`) under the first
                             calibration, `cm_<name>` for the others, the paper's features, and the seconds for
                             compiling, listing the steps, predicting and computing the features;
- `results/rr_networks.csv`  one row per network: its features and the seconds to compute them.

`release`: the same description for the release's plans as timed in the phase 4 full run, from the steps that
`experiments/cm_plans.py` cached in the main checkout (`results/raw/cm/plans`), with the paper's features from
`results/fp_features.csv`: `results/rr_release_plans.csv`.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
RES = ROOT / "results"
RAW = RES / "raw" / "rr"
DATASET = RES / "bench_v1"
CALS = ("v100_a", "v100_b")


def _quiet():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def pack(steps) -> tuple[list, np.ndarray]:
    uniq: dict = {}
    idx = np.fromiter((uniq.setdefault(s, len(uniq)) for s in steps), dtype=np.int32, count=len(steps))
    return list(uniq), idx


def one(row: dict, net: dict, plans: list[dict], modes: tuple[str, ...], out: str) -> tuple[str, float]:
    """Everything for one circuit; writes `<out>/<circuit>.pkl`."""
    from bench_generate import network_of

    from qctn.bench import from_ssa, network_hash
    from qctn.cost.steps import program_steps
    from qctn.execute import compile_plan
    from qctn.plans import qxtools as qx
    from qctn.rank.residual import paper_inputs
    from qctn.rank.select import network_inputs

    dest = Path(out) / f"{row['circuit']}.pkl"
    if dest.exists():
        return row["circuit"], 0.0
    t0 = time.perf_counter()
    _, circ, tn, arrays = network_of(row)
    build_s = time.perf_counter() - t0
    h = network_hash(tn, arrays)
    if h != net["hash"]:
        raise RuntimeError(f"{row['circuit']}: network hash {h} differs from the record's {net['hash']}")
    t1 = time.perf_counter()
    lg = qx.line_graph(tn)
    lg_s = time.perf_counter() - t1
    t1 = time.perf_counter()
    feats = network_inputs(circ, tn, arrays, lg)
    network = dict(circuit=row["circuit"], network=h, build_s=build_s, line_graph_s=lg_s,
                   network_inputs_s=time.perf_counter() - t1, **feats)
    leaves = list(tn.tensors)
    rows = []
    for p in plans:
        steps = from_ssa(leaves, p["ssa"])
        t1 = time.perf_counter()
        paper = paper_inputs(tn, steps)
        feat_s = time.perf_counter() - t1
        for mode in modes:
            r = dict(circuit=row["circuit"], hash=p["hash"], mode=mode, features_s=feat_s, paper=paper)
            if "error" in ((p.get("cost") or {}).get(mode) or {"error": "no compiled size"}):
                rows.append(dict(r, error="compile"))
                continue
            t1 = time.perf_counter()
            prog = compile_plan(tn, steps, hyper=(mode == "hyper"), arrays=arrays)
            t2 = time.perf_counter()
            packed = pack(program_steps(prog, "cupy"))
            t3 = time.perf_counter()
            rows.append(dict(r, ops=len(prog.ops), flops=prog.flops, peak_gb=prog.peak_bytes(8) / 2**30,
                             max_rank=max(prog.reduced_ranks, default=0), compile_s=t2 - t1, steps_s=t3 - t2,
                             steps=packed))
    with open(dest.with_suffix(".part"), "wb") as f:
        pickle.dump(dict(network=network, plans=rows), f)
    dest.with_suffix(".part").rename(dest)
    return row["circuit"], time.perf_counter() - t0


def bench(a) -> None:
    from qctn.bench import Dataset
    from qctn.bench.protocol import distinct

    _quiet()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = Dataset.load(DATASET)
    circ = pd.read_csv(RES / "bench_circuits.csv")
    if a.circuits:
        circ = circ[circ.circuit.isin(a.circuits.split(","))]
    nets = {n["circuit"]: n for n in ds.networks}
    by_c: dict[str, list] = {}
    for p in ds.plans:
        if p["repeat"] == 0 and p["hash"]:
            by_c.setdefault(p["circuit"], []).append(p)
    dense = {t["circuit"] for t in ds.timings if t["mode"] == "dense"}
    jobs = []
    for row in circ.sort_values("tensors", ascending=False).to_dict("records"):
        plans = [dict(hash=p["hash"], cost=p.get("cost"), ssa=ds.steps_of(p)) for p in distinct(by_c.get(row["circuit"], []))]
        modes = ("hyper", "dense") if row["circuit"] in dense else ("hyper",)
        jobs.append((row, nets[row["circuit"]], plans, modes, str(out)))
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs, initializer=_quiet) as ex:
        futs = [ex.submit(one, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            c, s = f.result()
            print(f"{i + 1}/{len(futs)} {c} {s:.1f}s", flush=True)
    print(f"done in {time.time() - t0:.0f} s, load {os.getloadavg()}")


def describe(model, packed, repeats: int = 3) -> tuple[dict, float]:
    """(cost_inputs, seconds of one plain prediction: the median of `repeats` calls of `sequence` on a model
    with an empty step cache, which is what a selector pays per candidate)."""
    from qctn.cost.model import CostModel
    from qctn.rank.residual import cost_inputs

    unique, index = packed
    ts = []
    for _ in range(repeats):
        fresh = CostModel(model.library, model.host, model.device)
        t0 = time.perf_counter()
        fresh.sequence(unique, index)
        ts.append(time.perf_counter() - t0)
    return cost_inputs(model, unique, index), float(np.median(ts))


def collect(a) -> None:
    from qctn import cost

    cals = {Path(c).stem[len("cm_cal_"):]: cost.load(c) for c in (a.cal or [RES / f"cm_cal_{n}.json" for n in CALS])}
    first = next(iter(cals))
    plans, networks = [], []
    files = sorted(Path(a.out).glob("*.pkl"))
    for i, f in enumerate(files):
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        networks.append(d["network"])
        for r in d["plans"]:
            row = {k: v for k, v in r.items() if k not in ("steps", "paper", "flops")}
            row.update(r["paper"])
            if "steps" in r:
                row["log2_flops_compiled"] = float(np.log2(r["flops"])) if r["flops"] else 0.0
                inputs, sec = describe(cals[first], r["steps"])
                row.update(inputs, predict_s=sec)
                for name, m in cals.items():
                    if name != first:
                        p = m.sequence(*r["steps"])
                        row[f"cm_{name}"], row[f"cm_add_{name}"] = p.seconds, p.additive
            plans.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)
    P, N = pd.DataFrame(plans), pd.DataFrame(networks)
    P.insert(3, "calibration", first)
    P.sort_values(["circuit", "mode", "hash"]).to_csv(RES / "rr_plans.csv", index=False, float_format="%.6g")
    N.sort_values("circuit").to_csv(RES / "rr_networks.csv", index=False, float_format="%.6g")
    ok = P[P.cm.notna()]
    print(f"rr_plans.csv: {len(P)} rows, {len(ok)} with a prediction ({ok.groupby('mode').size().to_dict()}); "
          f"rr_networks.csv: {len(N)} rows")
    print(ok[["compile_s", "steps_s", "predict_s", "features_s"]].describe().round(4).to_string())
    print(N[["build_s", "line_graph_s", "network_inputs_s"]].describe().round(4).to_string())


def release(a) -> None:
    """The release's plans of the full run: the same description from `cm_plans.py`'s cached steps."""
    import cm_plans

    from qctn import cost
    from qctn.paths import external_dir
    from qctn.rank.residual import cost_inputs

    cache = Path(a.cache) if a.cache else external_dir().parent / "results" / "raw" / "cm" / "plans"
    model = cost.load(RES / "cm_cal_v100_a.json")
    feats = pd.read_csv(RES / "fp_features.csv").drop(columns=["parse_s", "features_s"], errors="ignore")
    feats = feats.drop_duplicates("plan").set_index("plan")
    t = pd.read_csv(RES / "p4full_timing.csv")
    t = t[t.status == "ok"].set_index(["plan", "mode"])
    rows = []
    for r in cm_plans.load(cache):
        key = (r["plan"], r["mode"])
        if "steps" not in r or key not in t.index:
            continue
        m = t.loc[key]
        if r["ops"] != m.ops or abs(r["log2_flops"] - m.log2_flops) > 1e-6:
            continue  # another program than the one timed (hyperindex RQC: the gate draw was not recorded)
        row = dict(plan=r["plan"], circuit=r["circuit"], generator=r["generator"], mode=r["mode"], family=m.family,
                   tensors=m.tensors, node=m.node, t=m["mean"], **cost_inputs(model, *r["steps"]["cupy"]))
        if r["plan"] in feats.index:
            row.update(feats.loc[r["plan"]].to_dict())
        rows.append(row)
    df = pd.DataFrame(rows)
    df.sort_values(["mode", "circuit", "plan"]).to_csv(RES / "rr_release_plans.csv", index=False, float_format="%.6g")
    print(f"rr_release_plans.csv: {len(df)} rows ({df.groupby('mode').size().to_dict()}), "
          f"{df.max_cost.notna().sum()} with the paper's features")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bench")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default=str(RAW / "table"))
    p.add_argument("--circuits", default="")
    p = sub.add_parser("collect")
    p.add_argument("--out", default=str(RAW / "table"))
    p.add_argument("--cal", action="append")
    p = sub.add_parser("release")
    p.add_argument("--cache", default="")
    a = ap.parse_args(argv)
    {"bench": bench, "collect": collect, "release": release}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
