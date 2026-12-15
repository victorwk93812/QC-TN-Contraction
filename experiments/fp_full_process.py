"""Full-process benchmark on recorded data: is picking a plan worth its planning time, against plain MinFill?

    PYTHONPATH=src .venv/bin/python experiments/fp_full_process.py table     # needs external/ and the raw run
    PYTHONPATH=src .venv/bin/python experiments/fp_full_process.py analyse   # from the committed CSVs only
    PYTHONPATH=src .venv/bin/python experiments/fp_full_process.py all

No GPU. Inputs: `results/p3_generators_all.csv` (our generators' run times, phase 3), `results/p4full_timing.csv`
(GPU time of every release plan, phase 4 full run), `results/p4_timing.csv` (the small run, for run-to-run
noise), the release's plan files and stored models, and the full run's raw repeats (`results/raw/p4full/run1`
in the main checkout, or `--raw`). Definitions: `fp_core.py`; notes: `src/notes/ext-full-process.md`.

`table` writes
- `results/fp_plans.csv`: one row per mode, circuit and candidate plan: planning seconds of the generator, GPU
  seconds per contraction (mean, median, min, standard error, the means of the even and the odd repeats and of
  the first and last 25), compile and feature seconds, flops, the recorded and the held-out predicted time, the
  rankers' held-out scores and the release models' scores;
- `results/fp_generator_costs.csv`: planning seconds per mode, circuit and generator, also for generators
  without a timed plan;
- `results/fp_features.csv`: the 18 features of each plan and the seconds to parse the file and to compute them;
- `results/fp_overheads.csv`: the fixed costs (generators, compile, features, model call), summarised.

`analyse` writes
- `results/fp_picks.csv`: one row per mode, circuit and strategy at the measured 10 s limit: the pick, seconds
  saved per contraction, regret, overhead and break-even repeats N*;
- `results/fp_summary.csv`: savings and regret per strategy, by split, family and size, with bootstrap intervals;
- `results/fp_breakeven.csv`: per mode, time limit (10, 1, 0.1 s), strategy and sequential / parallel planning:
  share of circuits that break even by N = 1 ... 10^4, median N*, total time relative to MinFill;
- `results/fp_size.csv`, `results/fp_size_trend.csv`: the oracle's saving against circuit size;
- `results/fp_noise.csv`: repeat, same-plan and run-to-run variation, and the oracle's saving re-measured on
  repeats and on a run it wasn't selected on;
- `results/fp_identical.csv`: the savings when only the plans our generators reproduce step for step count;
- `results/fp_time_model.csv`: the two-number time model's coefficients and errors, recorded and held out;
- `results/fp_feasibility.csv`: circuits whose MinFill plan didn't fit the GPU while another plan ran.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp_core as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
MODES = ("hyper", "dense")  # hyperindex is the primary mode
SEEDS = (42, 1, 2)          # fold seeds, as in phase 2b; 42 is the one the strategies use
NTHREAD = 6
SCORES = {"pred_cv": "pred_cv_s", "ranker_ours_ndcg": "rk_ours_ndcg", "ranker_ours_pair": "rk_ours_pair",
          "ranker_release_ndcg": "rk_release_ndcg", "ranker_release_pair": "rk_release_pair",
          "release_label": "release_speedup",
          **{f"ranker_ours_{o}_s{s}": f"rk_ours_{o}_s{s}" for o in ("ndcg", "pair") for s in SEEDS[1:]}}
T_BINS = ([0, 0.03, 0.1, 0.3, 1, np.inf], ["<0.03 s", "0.03-0.1 s", "0.1-0.3 s", "0.3-1 s", ">1 s"])
FLOP_BINS = ([0, 30, 33, 36, 39, np.inf], ["<2^30", "2^30-33", "2^33-36", "2^36-39", ">2^39"])
ARITH_BINS = ([-1, 0.01, 0.1, 0.5, 1], ["<1%", "1-10%", "10-50%", ">50%"])


def main_checkout() -> Path:
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / name, index=False, float_format="%.6g")
    print(f"wrote results/{name}: {len(df)} rows")


# ---------------------------------------------------------------- table

def plan_features_timed(names) -> pd.DataFrame:
    """The 18 features of each plan file, with the seconds to parse the file and to compute the features."""
    from qctn.features import plan_features
    from qctn.paths import authors_plans
    from qctn.plans.authors import read_plan

    rows = []
    for name in names:
        t0 = time.perf_counter()
        plan = read_plan(authors_plans() / f"resultats_{name}.txt")
        t1 = time.perf_counter()
        feats = plan_features(plan)
        rows.append(dict(plan=name, parse_s=t1 - t0, features_s=time.perf_counter() - t1, **feats))
    return pd.DataFrame(rows)


def repeat_halves(raw: Path, keys: set) -> pd.DataFrame:
    """Per plan and mode, from the raw repeats: the means of the even and odd repeats (two interleaved halves)
    and of the first and last 25."""
    rows = []
    for p in sorted((raw / "circuits").glob("*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            t = np.asarray(r.get("times") or [], float)
            if (r["plan"], r["mode"]) in keys and len(t) >= 4:
                h = len(t) // 2
                rows.append({"plan": r["plan"], "mode": r["mode"], "t_even": t[0::2].mean(), "t_odd": t[1::2].mean(),
                             "t_first": t[:h].mean(), "t_last": t[h:].mean()})
    return pd.DataFrame(rows)


def release_scores(d: pd.DataFrame, objective: str) -> np.ndarray:
    """The release's stored model on each plan's own features, standardised with the release's scaler."""
    import xgboost as xgb

    from qctn.paths import authors_repo
    from qctn.rank.corrected import released_scaler
    from qctn.rank.data import FEATURES
    from qctn.rank.train import predict

    sc = released_scaler(objective)
    z = d.assign(**{f: (d[f].astype(float) - sc.loc[f, "mu"]) / sc.loc[f, "sigma"] for f in FEATURES[objective]})
    model = xgb.Booster()
    model.load_model(authors_repo() / "models" / f"opt_{objective}.json")
    return predict(model, z, objective)


def model_call_seconds(d: pd.DataFrame, objective: str = "ndcg", calls: int = 50) -> dict:
    """Seconds to load the release's stored model and to score one circuit's candidates (seven rows) with it."""
    import xgboost as xgb

    from qctn.paths import authors_repo
    from qctn.rank.train import predict

    t0 = time.perf_counter()
    model = xgb.Booster()
    model.load_model(authors_repo() / "models" / f"opt_{objective}.json")
    load = time.perf_counter() - t0
    rows = d.head(7)
    times = []
    for _ in range(calls):
        t0 = time.perf_counter()
        predict(model, rows, objective)
        times.append(time.perf_counter() - t0)
    return dict(load_s=load, predict_s=float(np.median(times)), predict_max_s=float(np.max(times)))


def overheads(plans: pd.DataFrame, costs: pd.DataFrame, feats: pd.DataFrame, call: dict) -> pd.DataFrame:
    def row(item, x, note=""):
        x = np.asarray(x, float)
        return dict(item=item, n=len(x), median_s=np.median(x), mean_s=x.mean(), p90_s=np.percentile(x, 90),
                    max_s=x.max(), note=note)

    h = costs[costs["mode"] == "hyper"]
    rows = [row(f"generator {g}", h.plan_s[h.generator == g], "login node, one process, 10 s limit for the solvers")
            for g in F.GENERATORS]
    rows.append(row("all generators, one after another", h.groupby("circuit").plan_s.sum()))
    rows.append(row("all generators, side by side", h.groupby("circuit").plan_s.max()))
    for m in MODES:
        rows.append(row(f"compile one plan ({m})", plans.compile_s[plans["mode"] == m], "recorded to 1 ms"))
    rows.append(row("features of one plan", feats.features_s, "from the plan's ranks"))
    rows.append(row("parse one plan file", feats.parse_s, "not part of the pipeline: its plans are in memory"))
    rows.append(dict(item="model call, 7 plans", n=50, median_s=call["predict_s"], max_s=call["predict_max_s"],
                     note="xgboost predict, release's opt_ndcg"))
    rows.append(dict(item="model load", n=1, median_s=call["load_s"], note="once per process"))
    return pd.DataFrame(rows)


def table(raw: Path) -> None:
    from qctn.features import FEATURE_NAMES
    from qctn.rank.data import FEATURES

    timing = pd.read_csv(OUT / "p4full_timing.csv")
    gens = pd.read_csv(OUT / "p3_generators_all.csv")
    built = {m: F.candidates(timing, gens, m) for m in MODES}
    plans = pd.concat([built[m][0] for m in MODES], ignore_index=True)
    costs = pd.concat([built[m][1].assign(mode=m) for m in MODES], ignore_index=True)

    feats = plan_features_timed(sorted(plans.plan.unique()))
    write(feats, "fp_features.csv")
    halves = repeat_halves(raw, set(zip(plans.plan, plans["mode"])))
    plans = plans.merge(feats[["plan", "features_s"]], on="plan").merge(halves, on=["plan", "mode"], how="left")
    if plans.t_even.isna().any():
        raise SystemExit(f"raw repeats missing for {plans.t_even.isna().sum()} plans under {raw}")

    parts = []
    for m in MODES:
        d = plans[plans["mode"] == m].merge(feats[["plan", *FEATURE_NAMES]], on="plan")
        d = d.sort_values(["circuit", "generator"]).reset_index(drop=True)
        t_mf = d.circuit.map(d[d.generator == "mf"].set_index("circuit").t)
        d["base_id"], d["label"] = d.circuit, t_mf / d.t
        d["fold"] = d.circuit.map(F.grouped_folds(d.circuit, 5, SEEDS[0]))
        d["pred_cv_s"] = F.out_of_fold(d, F.time_model_fold, seed=SEEDS[0])
        for obj in FEATURES:
            for seed in SEEDS:
                col = f"rk_ours_{obj}" + ("" if seed == SEEDS[0] else f"_s{seed}")
                d[col] = F.out_of_fold(d, F.ranker_fold(obj, seed=seed, nthread=NTHREAD), seed=seed)
            d[f"rk_release_{obj}"] = release_scores(d, obj)
        print(m, "plans", len(d), "circuits", d.circuit.nunique())
        parts.append(d.drop(columns=[*FEATURE_NAMES, "base_id", "label"]))
    plans = pd.concat(parts, ignore_index=True)
    call = model_call_seconds(feats)
    write(plans, "fp_plans.csv")
    write(costs, "fp_generator_costs.csv")
    write(overheads(plans, costs, feats, call), "fp_overheads.csv")


# ---------------------------------------------------------------- analyse

def predict_seconds() -> float:
    o = pd.read_csv(OUT / "fp_overheads.csv").set_index("item")
    return float(o.loc["model call, 7 plans", "median_s"])


def size_tables(plans: pd.DataFrame, picks: dict[float, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The oracle's saving against the size of the circuit's MinFill plan, at the measured limit; N* also at the
    shorter limits. The arithmetic share is c * flops / (b * ops + c * flops) of the two-number time model fitted
    to all candidate plans of the mode."""
    from scipy.stats import spearmanr

    a, b, c = F.fit_time_model(plans.ops.to_numpy(float), 2.0 ** plans.log2_flops.to_numpy(float),
                               plans.t.to_numpy(float))
    mf = plans[plans.generator == "mf"].set_index("circuit")
    o = picks[10.0][picks[10.0].strategy == "oracle"].set_index("circuit")
    o = o.assign(log2_flops=mf.log2_flops, ops=mf.ops)
    o["arith_share"] = c * 2.0 ** o.log2_flops / (a + b * o.ops + c * 2.0 ** o.log2_flops)
    for lim in (1.0, 0.1):
        p = picks[lim][picks[lim].strategy == "oracle"].set_index("circuit")
        o[f"nstar_seq_{lim:g}"] = p.nstar_seq
    binnings = {"tensors": o.size_bin,
                "t_mf": pd.cut(o.t_mf, T_BINS[0], labels=T_BINS[1]).astype(str),
                "log2_flops_mf": pd.cut(o.log2_flops, FLOP_BINS[0], labels=FLOP_BINS[1]).astype(str),
                "arithmetic_share": pd.cut(o.arith_share, ARITH_BINS[0], labels=ARITH_BINS[1]).astype(str)}
    order = {"tensors": F.SIZE_LABELS, "t_mf": T_BINS[1], "log2_flops_mf": FLOP_BINS[1], "arithmetic_share": ARITH_BINS[1]}
    rows = []
    for name, key in binnings.items():
        for label in order[name]:
            g = o[key == label]
            if not len(g):
                continue
            clear = (g.saving_s > 2 * g.se_diff) & (g.saving_rel > 0.04)
            rows.append(dict(
                binning=name, bin=label, circuits=len(g), t_mf_median_s=g.t_mf.median(),
                saving_median_s=g.saving_s.median(), saving_mean_s=g.saving_s.mean(), saving_max_s=g.saving_s.max(),
                saving_rel_median=g.saving_rel.median(), saving_rel_mean=g.saving_rel.mean(),
                saving_rel_p90=g.saving_rel.quantile(0.9), clear_0_04=float(clear.mean()),
                overhead_seq_median_s=g.overhead_seq_s.median(), nstar_seq_median=g.nstar_seq.median(),
                nstar_par_median=g.nstar_par.median(), nstar_seq_1_median=g["nstar_seq_1"].median(),
                nstar_seq_0_1_median=g["nstar_seq_0.1"].median(), nstar_seq_min=g.nstar_seq.min()))
    trend = []
    pos = o[o.saving_s > 0]
    for x in ("tensors", "log2_flops", "t_mf", "arith_share"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            row = dict(x=x, circuits=len(o), spearman_saving_s=spearmanr(o[x], o.saving_s).statistic,
                       spearman_saving_rel=spearmanr(o[x], o.saving_rel).statistic)
        if x in ("tensors", "t_mf"):  # saving ~ x^slope over the circuits with a positive saving
            row["loglog_slope"] = float(np.polyfit(np.log(pos[x]), np.log(pos.saving_s), 1)[0])
        trend.append(row)
    return pd.DataFrame(rows), pd.DataFrame(trend)


def time_models(plans: pd.DataFrame) -> pd.DataFrame:
    """The two-number time model t = a + b * ops + c * flops: the recorded one (fitted on the small run), the
    held-out refit (grouped 5-fold by circuit) and a fit on all candidate plans, with their relative errors."""
    def err(pred):
        r = np.abs(pred / plans.t - 1)
        return dict(plans=len(plans), rel_err_median=r.median(), rel_err_p90=r.quantile(0.9))

    est = pd.read_csv(OUT / "p4_estimate.csv").set_index("mode").loc[plans["mode"].iloc[0]]
    a, b, c = F.fit_time_model(plans.ops.to_numpy(float), 2.0 ** plans.log2_flops.to_numpy(float),
                               plans.t.to_numpy(float))
    rows = [dict(model="recorded pred_run_s (fit on the small run, 17 circuits)", a_s=est.a_s,
                 b_s_per_op=est.b_s_per_step, c_s_per_flop=est.c_s_per_flop, **err(plans.pred_run_s)),
            dict(model="pred_cv_s (refit, circuits held out)", **err(plans.pred_cv_s)),
            dict(model="fit on all candidate plans (in-sample)", a_s=a, b_s_per_op=b, c_s_per_flop=c,
                 **err(a + b * plans.ops + c * 2.0 ** plans.log2_flops))]
    return pd.DataFrame(rows)


def identical_only(plans: pd.DataFrame) -> pd.DataFrame:
    """The candidates our generators reproduce step for step (phase 3), on circuits whose MinFill plan is one of
    them: there the planning time and the GPU time belong to the same plan."""
    same = plans[plans.gen_identical.astype(str) == "True"]
    return same[same.circuit.isin(same.circuit[same.generator == "mf"])]


def feasibility(mode: str) -> pd.DataFrame:
    """Circuits where the MinFill plan could not be timed on the 16 GB card and another generator's plan was."""
    t = pd.read_csv(OUT / "p4full_timing.csv")
    t = t[(t["mode"] == mode) & t.generator.isin(F.GENERATORS)]
    mf = t[t.generator == "mf"].set_index("circuit")
    rows = []
    for c, g in t.groupby("circuit"):
        if c in mf.index and mf.status[c] not in F.OK:
            ok = g[g.status.isin(F.OK) & (g.source == mf.source[c])]
            rows.append(dict(mode=mode, circuit=c, tensors=g.tensors.max(), minfill_status=mf.status[c].split(":")[0],
                             minfill_peak_gb=mf.peak_gb[c], plans_timed=len(ok),
                             generators="+".join(sorted(ok.generator)), fastest_s=ok["mean"].min()))
    return pd.DataFrame(rows)


def reselected(plans: pd.DataFrame, select: str, score: str) -> pd.DataFrame:
    """Per circuit: the relative saving of the plan that is fastest on `select`, measured on `select` (biased
    upwards: the minimum of noisy numbers) and on `score` (measurements the selection didn't see)."""
    rows = []
    for c, g in plans.groupby("circuit"):
        i, mf = g[select].to_numpy().argmin(), (g.generator == "mf").to_numpy()
        rows.append(dict(circuit=c, selected=1 - g[select].to_numpy()[i] / g[select].to_numpy()[mf][0],
                         scored=1 - g[score].to_numpy()[i] / g[score].to_numpy()[mf][0]))
    return pd.DataFrame(rows)


def noise_table(plans: pd.DataFrame, mode: str) -> pd.DataFrame:
    rows = []

    def add(item, value, n, note=""):
        rows.append(dict(mode=mode, item=item, value=value, n=n, note=note))

    p = plans
    add("repeat cv, median", p.cv.median(), len(p), "sd / mean of the 50 runs of a plan")
    add("repeat cv, 95th percentile", p.cv.quantile(0.95), len(p))
    add("standard error of the mean / mean, median", (p.se / p.t).median(), len(p), "cv / sqrt(50)")
    r = np.abs(p.t_even / p.t_odd - 1)
    add("even vs odd repeats, median |ratio - 1|", r.median(), len(p), "two interleaved halves of one session")
    add("even vs odd repeats, 95th percentile", r.quantile(0.95), len(p))
    add("last 25 / first 25 repeats, median", (p.t_last / p.t_first).median(), len(p), "drift within a plan's runs")
    add("last 25 / first 25, 95th percentile of |ratio - 1|", np.abs(p.t_last / p.t_first - 1).quantile(0.95), len(p))
    t_mf = p.circuit.map(p[p.generator == "mf"].set_index("circuit").t)
    d = p[p.dup_of_minfill.astype(bool) & (p.generator != "mf")]
    if len(d):
        ratio = d.t / t_mf[d.index]
        add("identical plan / MinFill plan, median", ratio.median(), len(d), "release plans that equal MinFill")
        add("identical plan / MinFill plan, max |ratio - 1|", np.abs(ratio - 1).max(), len(d))
        add("identical plan / MinFill plan, sd of log ratio", np.log(ratio).std(ddof=1), len(d))

    # the small run (job 224785, another node and day): the same plans, measured again
    small = pd.read_csv(OUT / "p4_timing.csv")
    small = small[(small["mode"] == mode) & small.status.isin(F.OK)][["plan", "mean"]].rename(columns={"mean": "t_small"})
    b = p.merge(small, on="plan")
    b = b[b.circuit.isin(b.circuit[b.generator == "mf"])]
    if len(b):
        lr = np.log(b.t / b.t_small)
        within = lr - lr.groupby(b.circuit).transform("mean")
        k = b.groupby("circuit").size()
        sd = float(np.sqrt((within**2).sum() / (len(b) - len(k))))
        add("full run / small run, median", float(np.exp(lr.median())), len(b), f"{len(k)} circuits")
        add("run-to-run sd of a plan's log time within a circuit", sd, len(b),
            "after removing the circuit's mean ratio; both runs' noise")
        add("apparent best-of-7 saving if all plans were equal", 1.352 * sd / np.sqrt(2), len(b),
            "E[max of 7 normals] x one run's sd")
        for sel, sc, what in (("t", "t_small", "selected on the full run, scored on the small run"),
                              ("t_small", "t", "selected on the small run, scored on the full run")):
            h = reselected(b, sel, sc)
            add(f"oracle saving, {what}: where selected (mean)", h.selected.mean(), len(h))
            add(f"oracle saving, {what}: where scored (mean)", h.scored.mean(), len(h))
            add(f"oracle saving, {what}: where scored (median)", h.scored.median(), len(h))
    h = reselected(p, "t_even", "t_odd")
    add("oracle saving, selected on even repeats: where selected (mean)", h.selected.mean(), len(h))
    add("oracle saving, selected on even repeats: on odd repeats (mean)", h.scored.mean(), len(h))
    add("oracle saving, selected on even repeats: where selected (median)", h.selected.median(), len(h))
    add("oracle saving, selected on even repeats: on odd repeats (median)", h.scored.median(), len(h))
    return pd.DataFrame(rows)


def analyse() -> None:
    plans = pd.read_csv(OUT / "fp_plans.csv")
    costs = pd.read_csv(OUT / "fp_generator_costs.csv")
    predict_s = predict_seconds()
    specs = F.strategy_specs(SCORES)
    score_cols = tuple(c for c in SCORES.values() if c != "release_speedup")
    all_picks, summaries, breakevens, sizes, trends, noises = [], [], [], [], [], []
    models, feasible, identical = [], [], []
    for mode in MODES:
        p, c = plans[plans["mode"] == mode], costs[costs["mode"] == mode]
        picks = {}
        for limit in F.LIMITS:
            pl, cl = F.apply_limit(p, c, limit, score_cols)
            picks[limit] = F.evaluate(pl, cl, specs, predict_s)
            head = dict(mode=mode, limit_s=limit)
            by = ("split", "family", "size_bin") if limit == F.MEASURED_LIMIT else ()
            sm = F.summarise(picks[limit], by)
            summaries.append(sm.assign(**head)[[*head, *sm.columns]])
            be = F.break_even_table(picks[limit])
            breakevens.append(be.assign(**head)[[*head, *be.columns]])
        all_picks.append(picks[F.MEASURED_LIMIT].assign(mode=mode))
        size, trend = size_tables(p, picks)
        sizes.append(size.assign(mode=mode))
        trends.append(trend.assign(mode=mode))
        noises.append(noise_table(p, mode))
        models.append(time_models(p).assign(mode=mode))
        feasible.append(feasibility(mode))
        # sensitivity: only the plans our generators reproduce, against all candidates on the same circuits
        same = identical_only(p)
        for name, sub in (("identical", same), ("all_same_circuits", p[p.circuit.isin(same.circuit)])):
            sm = F.summarise(F.evaluate(sub, c, specs, predict_s), by=())
            identical.append(sm.assign(mode=mode, plans=name, candidates_total=len(sub)))
    picks = pd.concat(all_picks, ignore_index=True)
    write(picks[["mode", *[c for c in picks.columns if c != "mode"]]], "fp_picks.csv")
    summary, breakeven = pd.concat(summaries, ignore_index=True), pd.concat(breakevens, ignore_index=True)
    write(summary, "fp_summary.csv")
    write(breakeven, "fp_breakeven.csv")
    size = pd.concat(sizes, ignore_index=True)
    write(size[["mode", *[c for c in size.columns if c != "mode"]]], "fp_size.csv")
    write(pd.concat(trends, ignore_index=True), "fp_size_trend.csv")
    write(pd.concat(noises, ignore_index=True), "fp_noise.csv")
    first = ["mode", "plans", "candidates_total"]
    ident = pd.concat(identical, ignore_index=True)
    write(ident[[*first, *[c for c in ident.columns if c not in first]]], "fp_identical.csv")
    tm = pd.concat(models, ignore_index=True)
    write(tm[["mode", *[c for c in tm.columns if c != "mode"]]], "fp_time_model.csv")
    write(pd.concat(feasible, ignore_index=True), "fp_feasibility.csv")

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    main_rows = ["random", "flops", "pred_small_run", "pred_cv", "ranker_ours_ndcg", "ranker_ours_pair",
                 "ranker_release_ndcg", "ranker_release_pair", "oracle", "pair_gn_oracle", "pair_minfill_mrs_oracle",
                 "pair_minfillbg_mrs_oracle", "pair_minfill_mrs_flops"]
    s = summary[(summary["mode"] == "hyper") & (summary.limit_s == 10) & (summary.group_by == "all")]
    print(s.set_index("strategy").loc[main_rows, ["circuits", "saving_mean_s", "saving_median_s", "saving_rel_mean",
                                                    "saving_total_rel", "regret_mean_s", "faster", "clear_0.04"]].round(4))
    b = breakeven[(breakeven["mode"] == "hyper") & (breakeven.run == "seq")]
    for limit in F.LIMITS:
        print(f"limit {limit:g} s, sequential")
        print(b[b.limit_s == limit].set_index("strategy").loc[main_rows, [
            "overhead_median_s", "nstar_median", "never", *[f"share_n{n}" for n in F.REPEATS]]].round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["table", "analyse", "all"])
    ap.add_argument("--raw", type=Path, help="the full run's raw output (default: results/raw/p4full/run1 in "
                                             "the main checkout)")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    if a.step in ("table", "all"):
        table(a.raw or main_checkout() / "results" / "raw" / "p4full" / "run1")
    if a.step in ("analyse", "all"):
        analyse()
