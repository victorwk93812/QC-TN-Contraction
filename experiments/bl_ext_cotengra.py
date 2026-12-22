"""Extension: cotengra search. Not one of the paper's seven generators.

    # CPU, once: which networks, with which time budget
    PYTHONPATH=src .venv/bin/python experiments/bl_ext_cotengra.py circuits [--shards 16]
    # compute nodes, one Slurm array task per shard (scripts/slurm/bl_run.sbatch)
    PYTHONPATH=src .venv/bin/python experiments/bl_ext_cotengra.py run --shard K --out results/raw/bl/ext_cotengra
    # afterwards: the plan records as their own dataset, and a table
    PYTHONPATH=src .venv/bin/python experiments/bl_ext_cotengra.py collect --raw results/raw/bl/ext_cotengra

cotengra's hyper-optimiser (0.8.3; methods `greedy` and `labels`, its defaults without KaHyPar; one process)
searches contraction trees for the network in hyperindex form: one label per group of indices that the leaves
are diagonal along, as the executor's hyperindex mode has them, so a label can sit on more than two tensors.
Two searches per network, each given the same time, which is what the seven generators took on that network
(standard limits, Girvan-Newman counted up to `--gn-limit` seconds; `results/bl_planning.csv`):

- `cotengra_flops`: cotengra's default objective (`minimize="flops"`), which knows nothing of this machine;
- `cotengra_seconds`: the objective is the run time this project's cost model predicts for the tree as the
  executor would run it (`qctn.cost`, calibration `v100_a`: the tree's path is compiled with
  `qctn.execute.compile_plan` and priced by `CostModel.predict_steps`), with a penalty when the plan needs more
  than `--limit-gb` of device memory by the count with copies (`bl_core.step_memory`) or more than 52 einsum
  labels. The objective's own time is part of the search's time.

Each search gives one plan: the best tree by its objective, as a step list for the executor. Output per network:
`<out>/plans/<circuit>.jsonl` (the network record and two plan records, generators `cotengra_flops` and
`cotengra_seconds`, with `planning_s` the wall time of the whole search) and `<out>/sizes/<circuit>.jsonl`
(`bl_core.plan_size` of each plan). `collect` writes the dataset `results/bench_large_v1_ext_cotengra/` and
`results/bl_ext_cotengra_planning.csv`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402
from bench_generate import network_of, network_record, plan_cost  # noqa: E402

RESULTS = B.RESULTS
LABEL = "extension: cotengra search"
DATASET = RESULTS / "bench_large_v1_ext_cotengra"
OBJECTIVES = ("flops", "seconds")
PENALTY = 20.0  # added to the score (log2 of the predicted picoseconds) of a plan that does not fit


def hyper_inputs(tn, arrays) -> tuple[list[list[int]], dict[int, int]]:
    """The network in hyperindex form for cotengra: per leaf (in `tn.tensors` order) its labels, one per group
    of indices connected through the leaves' diagonal relations, and the labels' dimensions. The same groups as
    `qctn.execute.compile_plan(hyper=True)` makes."""
    from qctn.execute import diagonal_groups

    parent: dict = {}

    def find(x):
        root = x
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while x != root:
            parent[x], x = root, parent[x]
        return root

    for t, ix in tn.tensors.items():
        for g in diagonal_groups(arrays[t]):
            for k in g[1:]:
                parent[find(ix[k])] = find(ix[g[0]])
    label: dict = {}
    inputs, size = [], {}
    for t, ix in tn.tensors.items():
        row = []
        for x in ix:
            lab = label.setdefault(find(x), len(label))
            if lab not in row:
                row.append(lab)
                size[lab] = tn.dims[x]
        inputs.append(row)
    return inputs, size


def path_to_ssa(path, n: int) -> list[list[int]]:
    """A linear path (pairs of positions in the list of remaining tensors, the result appended) as SSA pairs."""
    ids = list(range(n))
    out = []
    for k, (i, j) in enumerate(path):
        a, b = ids[i], ids[j]
        for pos in sorted((i, j), reverse=True):
            ids.pop(pos)
        ids.append(n + k)
        out.append([a, b])
    return out


class Seconds:
    """cotengra objective: log2 of the predicted run time of the trial's tree, plus a penalty if it doesn't fit.

    `seconds_objective` mixes this into cotengra's `FlopsObjective`: a trial is scored by the predicted seconds,
    which is what the hyper-optimiser minimises and steers its parameters by; the subtree reconfiguration inside
    a trial keeps cotengra's local cost (flops), since its dynamic programming only knows its own costs."""

    def setup(self, tn, arrays, model, limit_gb: float):
        self.tn, self.arrays, self.model, self.limit = tn, arrays, model, limit_gb
        self.leaves = list(tn.tensors)
        self.trials = 0
        self.seconds_in_objective = 0.0
        return self

    def evaluate(self, ssa) -> dict:
        from qctn.bench import from_ssa
        from qctn.cost.steps import program_steps
        from qctn.execute import compile_plan

        try:
            p = compile_plan(self.tn, from_ssa(self.leaves, ssa), hyper=True, arrays=self.arrays)
        except ValueError:
            return dict(score=PENALTY + 100.0, fits=False)
        st = program_steps(p, "cupy")
        sec = self.model.predict_steps(st).seconds
        gb = B.step_memory(p, st)[1] * B.ITEMSIZE / 2**30
        over = gb > self.limit
        return dict(score=math.log2(max(sec, 1e-9) * 1e12) + (PENALTY + math.log2(gb / self.limit) if over else 0.0),
                    fits=not over, seconds=sec, gb=gb)

    def __call__(self, trial) -> float:
        from cotengra.scoring import ensure_basic_quantities_are_computed

        t0 = time.time()
        ensure_basic_quantities_are_computed(trial)
        tree = trial["tree"]
        r = self.evaluate(path_to_ssa(tree.get_path(), len(self.leaves)))
        self.trials += 1
        self.seconds_in_objective += time.time() - t0
        return r["score"]


def seconds_objective(tn, arrays, model, limit_gb: float):
    from cotengra.scoring import FlopsObjective

    cls = type("SecondsObjective", (Seconds, FlopsObjective), {})
    return cls().setup(tn, arrays, model, limit_gb)


def search(tn, arrays, objective: str, max_time: float, model, limit_gb: float,
           opts: dict | None = None) -> dict:
    """One cotengra search. Returns the best tree's SSA steps, the wall time and what the search did."""
    import cotengra as ctg

    t0 = time.time()
    inputs, size = hyper_inputs(tn, arrays)
    obj = seconds_objective(tn, arrays, model, limit_gb) if objective == "seconds" else None
    opt = ctg.HyperOptimizer(minimize=obj if obj else "flops", max_time=max_time, max_repeats=1_000_000,
                             parallel=False, progbar=False, on_trial_error="raise", **(opts or {}))
    tree = opt.search(inputs, [], size)
    ssa = path_to_ssa(tree.get_path(), len(inputs))
    meta = dict(objective=objective, max_time=max_time, trials=len(opt.scores), methods=list(opt._methods),
                best_score=float(min(opt.scores)) if opt.scores else None, labels=len(size),
                tree_log2_flops=float(math.log2(tree.total_flops())), tree_log2_size=float(math.log2(tree.max_size())))
    if obj:
        meta.update(objective_s=round(obj.seconds_in_objective, 2), limit_gb=limit_gb)
    return dict(ssa=ssa, planning_s=time.time() - t0, meta=meta)


def circuits(a) -> None:
    sl = pd.read_csv(a.size_list)
    pl = pd.read_csv(a.planning)
    pl = pl[pl.time_limit.isna() | (pl.time_limit == 10.0)]
    gn = pl[pl.generator == "gn"].set_index("circuit").planning_s.clip(upper=a.gn_limit)
    budget = pl[pl.generator != "gn"].groupby("circuit").planning_s.sum() + gn
    keep = sl[(sl.role == "frontier") | (sl.beyond_grid_share > 0.3) & sl.role.isin(["candidate", "near"])]
    c = pd.read_csv(a.circuits_file).set_index("circuit")
    df = c.loc[keep.circuit].reset_index()
    df["role"] = keep.role.values
    df["budget_s"] = df.circuit.map(budget).round(1)
    df = df.sort_values("budget_s", ascending=False).reset_index(drop=True)
    df["gen_shard"] = [i % a.shards for i in range(len(df))]
    df.to_csv(a.out, index=False)
    print(f"{len(df)} networks, {a.shards} shards, {2 * df.budget_s.sum() / 3600:.2f} CPU-hours of search -> {a.out}")
    print(df.groupby("role").budget_s.agg(["count", "median", "max"]).round(1).to_string())


def run_circuit(row, a, out: Path, mods: dict) -> dict:
    import cotengra as ctg

    from qctn.bench import from_ssa, make, plan_hash, write_jsonl
    from qctn.bench.provenance import code_version, host_class

    t0 = time.time()
    c, circ, tn, arrays = network_of(row)
    net = network_record(row, c, circ, tn, arrays)
    leaves = list(tn.tensors)
    records, sizes = [net], []
    for k, objective in enumerate(a.objectives.split(",")):
        load = round(os.getloadavg()[0], 2)
        r = search(tn, arrays, objective, float(row["budget_s"]), mods["a"], a.limit_gb)
        gen = f"cotengra_{objective}"
        steps = from_ssa(leaves, r["ssa"])
        h = plan_hash(net["hash"], r["ssa"])
        size = B.plan_size(tn, steps, arrays, mods)
        sizes.append(dict(hash=h, circuit=row["circuit"], generator=gen, **size))
        version = (f"{LABEL}; cotengra {ctg.__version__}; objective "
                   + ("flops (cotengra's default)" if objective == "flops" else "predicted seconds (qctn.cost, v100_a)")
                   + f"; {code_version()}")
        records.append(make(
            "plan", id=f"{row['circuit']}/{gen}/{row['budget_s']:g}s/0", hash=h, network=net["hash"],
            circuit=row["circuit"], generator=gen, generator_version=version, seed=None,
            time_limit=float(row["budget_s"]), repeat=0, planning_s=round(r["planning_s"], 4), host=host_class(),
            steps=r["ssa"], n_steps=len(r["ssa"]), status="ok", fallback=False, cost=plan_cost(tn, steps, arrays),
            meta=dict(r["meta"], order=k, load1=load, extension=LABEL)))
        print(f"{time.strftime('%H:%M:%S')} {row['circuit']} {gen}: {r['planning_s']:.1f} s, "
              f"{r['meta']['trials']} trials, "
              + (size["error"] if "error" in size else f"2^{size['log2_flops']:.1f} flops, "
                 f"{size['peak_copy_gb']:.3g} GB, {size['pred_a_s']:.3g} s"), flush=True)
    (out / "sizes" / f"{row['circuit']}.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sizes))
    part = out / "plans" / f"{row['circuit']}.jsonl.part"
    write_jsonl(part, records)
    part.rename(out / "plans" / f"{row['circuit']}.jsonl")
    return dict(circuit=row["circuit"], seconds=round(time.time() - t0, 1))


def run(a) -> None:
    from qctn.bench.provenance import code_version, host_class, node_name

    out = Path(a.out)
    for d in ("plans", "sizes", "tasks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    k = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    df = pd.read_csv(a.circuits_file)
    mine = df[df.circuit.isin(a.circuits.split(","))] if a.circuits else df[df.gen_shard == k]
    if a.budget is not None:
        mine = mine.assign(budget_s=a.budget)
    job = os.environ.get("SLURM_JOB_ID") or "local"
    info = dict(shard=k, args=dict(vars(a)), host=host_class(), node=node_name(), job=job, code=code_version(),
                load_start=os.getloadavg(), circuits=[])
    task_file = out / "tasks" / f"shard{max(k, 0):03d}_{job}_{os.getpid()}.json"
    mods = B.models()
    t0 = time.time()
    for row in mine.to_dict("records"):
        if (out / "plans" / f"{row['circuit']}.jsonl").exists():
            continue
        info["circuits"].append(run_circuit(row, a, out, mods))
        task_file.write_text(json.dumps(info, indent=1))
    info.update(seconds=round(time.time() - t0, 1), load_end=os.getloadavg())
    task_file.write_text(json.dumps(info, indent=1))
    print(f"shard {k}: {len(info['circuits'])} circuits in {info['seconds']} s", flush=True)


def collect(a) -> None:
    from qctn.bench import Dataset, read_jsonl

    nets, plans, steps, sizes = [], [], {}, {}
    for raw in map(Path, a.raw):
        for f in sorted((raw / "plans").glob("*.jsonl")):
            for r in read_jsonl(f):
                if r["record"] == "network":
                    nets.append(r)
                else:
                    steps.setdefault(r["hash"], r["steps"])
                    plans.append(dict(r, steps=None))
        for f in sorted((raw / "sizes").glob("*.jsonl")):
            for line in f.read_text().splitlines():
                s = json.loads(line)
                sizes[(s["circuit"], s["generator"])] = s
    old = Dataset.load(a.dataset) if Path(a.dataset).exists() else Dataset()
    ds = Dataset(nets, plans, old.timings, steps)
    problems = ds.validate()
    if problems:
        sys.exit("invalid dataset:\n" + "\n".join(problems[:20]))
    ds.save(a.dataset)
    rows = []
    for p in plans:
        s, m = sizes[(p["circuit"], p["generator"])], p["meta"]
        rows.append(dict(circuit=p["circuit"], generator=p["generator"], label=LABEL, time_limit=p["time_limit"],
                         planning_s=p["planning_s"], trials=m["trials"], objective_s=m.get("objective_s"),
                         plan=p["hash"], load1=m.get("load1"),
                         **{k: s.get(k) for k in ("ops", "log2_flops", "peak_gb", "peak_copy_gb", "pred_a_s",
                                                  "pred_b_s", "beyond_grid_share", "error")}))
    df = pd.DataFrame(rows)
    df["fit"] = [B.fit_class({"error": e} if isinstance(e, str) else {"peak_copy_gb": g}, a.limit_gb)
                 for e, g in zip(df.error, df.peak_copy_gb)]
    df.to_csv(a.out, index=False)
    print(f"{LABEL}: {len(nets)} networks, {len(plans)} plans -> {a.dataset}, {a.out}")
    print(df.groupby("generator").agg(n=("circuit", "size"), fits=("fit", lambda x: int((x == "fits").sum())),
                                      trials=("trials", "median"), planning_s=("planning_s", "median"),
                                      pred_s=("pred_a_s", "median")).round(2).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=LABEL)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("circuits")
    p.add_argument("--size-list", default=str(RESULTS / "bl_size_list.csv"))
    p.add_argument("--planning", default=str(RESULTS / "bl_planning.csv"))
    p.add_argument("--circuits-file", default=str(RESULTS / "bl_circuits.csv"))
    p.add_argument("--out", default=str(RESULTS / "bl_ext_cotengra_circuits.csv"))
    p.add_argument("--gn-limit", type=float, default=30.0)
    p.add_argument("--shards", type=int, default=16)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=None, help="default: $SLURM_ARRAY_TASK_ID")
    p.add_argument("--circuits", default="")
    p.add_argument("--circuits-file", default=str(RESULTS / "bl_ext_cotengra_circuits.csv"))
    p.add_argument("--objectives", default=",".join(OBJECTIVES))
    p.add_argument("--budget", type=float, default=None, help="seconds per search instead of the table's (tests)")
    p.add_argument("--limit-gb", type=float, default=B.FIT_GB)
    p = sub.add_parser("collect")
    p.add_argument("--raw", nargs="+", required=True)
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--out", default=str(RESULTS / "bl_ext_cotengra_planning.csv"))
    p.add_argument("--limit-gb", type=float, default=B.FIT_GB)
    a = ap.parse_args(argv)
    {"circuits": circuits, "run": run, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    sys.exit(main())
