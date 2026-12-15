"""Full-process benchmark: planning + selection + N contractions against plain MinFill, from recorded timings.

Pure functions on tables (no GPU, no release data). `experiments/fp_full_process.py` builds the tables and writes
the results; `src/notes/ext-full-process.md` has the definitions and the numbers.

For one circuit and a strategy s that contracts the same network N times:

    T_s(N) = fixed_s + N * t_s,    fixed_s = planning + selection + compiling the chosen plan

where planning is the measured run time of every generator the strategy needs, and t_s is the measured GPU time
of one contraction of the plan it picks (the mean of 50 runs). MinFill alone is the baseline. Then

    saving_s   = t_mf - t_s                       seconds saved per contraction
    regret_s   = t_s - min over candidates of t   seconds lost per contraction against the best candidate
    overhead_s = fixed_s - fixed_mf               extra seconds before the first contraction
    N*_s       = overhead_s / saving_s            repeats needed to pay for it (infinite if saving_s <= 0)
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

GENERATORS = ("mf", "gn", "minfill_mrs", "minfillbg_mrs", "fc", "jdrasil", "tamaki")
# Solvers run with a time limit (`budget_s` in p3_generators_all.csv). The first three are anytime: stopped at
# the limit, their best decomposition so far becomes the plan. The two MinFill heuristics are not: stopped, they
# give nothing usable and the pipeline falls back to the MinFill plan (deviations.md, phase 3).
ANYTIME = ("fc", "jdrasil", "tamaki")
FALLBACK = ("minfill_mrs", "minfillbg_mrs")
MEASURED_LIMIT = 10.0
LIMITS = (10.0, 1.0, 0.1)
REPEATS = (1, 10, 100, 1000, 10000)
PAIRS = ("gn", "minfill_mrs", "minfillbg_mrs")  # fast alternatives for the cheap pair MinFill + one
SIZE_BINS = [0, 500, 1000, 2500, np.inf]
SIZE_LABELS = ["<=500", "501-1000", "1001-2500", ">2500"]
OK = ("ok", "budget")


# ---------------------------------------------------------------- the table of costs per circuit and plan

def generator_costs(gens: pd.DataFrame, networks: dict[str, str]) -> pd.DataFrame:
    """Planning seconds per circuit and generator: one row per pair with a measured time.

    `gens` is p3_generators_all.csv; `networks` maps a circuit to the network its MinFill plan was timed on.
    Preference: the `authors` row on that network, then the `canonical` row on that network, then any
    `canonical` row of the circuit (`plan_src` says which). Generators not run (gn above 5000 tensors) have no row.
    """
    g = gens[gens.ours_elapsed_s.notna()]
    rows = []
    for (circuit, gen), h in g.groupby(["circuit", "generator"], sort=False):
        if circuit not in networks:
            continue
        same = h[h.network == networks[circuit]]
        for src, cand in (("authors", same[same.choice == "authors"]), ("canonical", same[same.choice == "canonical"]),
                          ("canonical_other_network", h[h.choice == "canonical"])):
            if len(cand):
                r = cand.iloc[0]
                rows.append(dict(circuit=circuit, generator=gen, plan_s=float(r.ours_elapsed_s), plan_src=src,
                                 gen_identical=r.identical, gen_fallback=bool(r.ours_fallback)))
                break
    return pd.DataFrame(rows)


def candidates(timing: pd.DataFrame, gens: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(plans, costs) for one mode.

    `plans`: the timed plans of the seven generators on circuits whose MinFill plan was timed, restricted to the
    MinFill plan's network (a plan made on another network contracts something else) and to generators with a
    measured planning time. `t` is the mean of the measured runs. `costs`: `generator_costs` for those circuits.
    """
    t = timing[(timing["mode"] == mode) & timing.generator.isin(GENERATORS) & timing.status.isin(OK)]
    mf = t[t.generator == "mf"].set_index("circuit")
    if mf.index.has_duplicates:
        raise ValueError("more than one timed MinFill plan for a circuit")
    networks = mf.source.to_dict()
    c = t[t.circuit.isin(mf.index)].copy()
    c = c[c.source == c.circuit.map(networks)]
    costs = generator_costs(gens, networks)
    c = c.merge(costs, on=["circuit", "generator"], how="inner")
    c = c[c.circuit.isin(c.circuit[c.generator == "mf"])]  # MinFill needs a planning time too
    costs = costs[costs.circuit.isin(c.circuit)]
    split = timing[timing.split.notna()].groupby("circuit").split.first()
    c["split"] = c.circuit.map(split).fillna("unlabelled")
    c["size_bin"] = pd.cut(c.groupby("circuit").tensors.transform("max"), SIZE_BINS, labels=SIZE_LABELS).astype(str)
    c["se"] = c.cv * c["mean"] / np.sqrt(c.n)
    c = c.rename(columns={"mean": "t", "median": "t_median", "min": "t_min"})
    cols = ["circuit", "plan", "generator", "mode", "source", "split", "family", "size_bin", "tensors", "steps",
            "ops", "log2_flops", "peak_gb", "compile_s", "n", "t", "t_median", "t_min", "cv", "se", "pred_run_s",
            "release_speedup", "dup_of_minfill", "plan_s", "plan_src", "gen_identical", "gen_fallback"]
    return c[cols].sort_values(["circuit", "generator"]).reset_index(drop=True), costs.reset_index(drop=True)


def apply_limit(plans: pd.DataFrame, costs: pd.DataFrame, limit: float, score_cols: tuple[str, ...] = (),
                measured: float = MEASURED_LIMIT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the tables would be had the solvers' time limit been `limit` seconds instead of `measured`.

    A solver that took `e` seconds would take min(e, limit + max(e - measured, 0)): the part over the measured
    limit is the time to stop the process and read its output, kept as it is. Assumptions, both stated in the
    notes: an anytime solver stopped earlier gives a plan that is as fast (optimistic; not measured), and a
    MinFill heuristic that needs longer than `limit` gives the MinFill plan (its row takes the MinFill plan's
    time, size and scores). MinFill and Girvan-Newman have no limit and are unchanged.
    """
    if limit >= measured:
        return plans.assign(stopped=False), costs

    def capped(e, gen):
        lim = gen.isin(ANYTIME + FALLBACK).to_numpy()
        return np.where(lim, np.minimum(e, limit + np.maximum(e - measured, 0.0)), e)

    costs = costs.assign(plan_s=capped(costs.plan_s.to_numpy(), costs.generator))
    plans = plans.copy()
    stopped = (plans.generator.isin(FALLBACK) & (plans.plan_s > limit)).to_numpy()
    plans["plan_s"] = capped(plans.plan_s.to_numpy(), plans.generator)
    take = ["t", "t_median", "t_min", "se", "log2_flops", "ops", "compile_s", "pred_run_s", *score_cols]
    take = [k for k in take if k in plans.columns]
    mf = plans[plans.generator == "mf"].set_index("circuit")[take]
    plans.loc[stopped, take] = mf.loc[plans.circuit[stopped]].to_numpy()
    plans["stopped"] = stopped
    return plans, costs


# ---------------------------------------------------------------- strategies

def break_even(overhead: float, saving: float) -> float:
    """Repeats N* from which the strategy is ahead of MinFill for good: T_s(N) <= T_mf(N) for every N >= N*.

    overhead / saving if the pick is faster (0 if there is no overhead to pay back); infinite if the pick is
    slower, or as fast with an overhead. A slower pick with a negative overhead (a generator quicker than our
    MinFill) is ahead only for the first few repeats and counts as never."""
    if saving > 0:
        return max(overhead, 0.0) / saving
    return 0.0 if saving == 0 and overhead <= 0 else math.inf


def _weights_min(x: np.ndarray) -> np.ndarray:
    """Equal weights on the rows holding the minimum of x (ties are split evenly)."""
    w = (x == np.nanmin(x)).astype(float)
    return w / w.sum()


def strategy_specs(score_cols: dict[str, str] | None = None) -> list[dict]:
    """The strategies: name, the generators that must run (None = all seven), how the plan is picked among their
    plans (`min:<column>`, `max:<column>`, `uniform`, `only`), and what selecting costs besides planning
    (`none`, `compile` = compile every candidate to count its flops, `features` = features of every candidate
    plus one model call). `score_cols` maps a strategy name to a column: a predicted time (names starting with
    `pred`, lower is better) or a ranker score (higher is better)."""
    s = [dict(name="minfill", needs=("mf",), pick="only", select="none"),
         dict(name="random", needs=None, pick="uniform", select="none"),
         dict(name="flops", needs=None, pick="min:log2_flops", select="compile"),
         dict(name="pred_small_run", needs=None, pick="min:pred_run_s", select="compile"),
         dict(name="oracle", needs=None, pick="min:t", select="none")]
    for name, col in (score_cols or {}).items():
        kind = "compile" if name.startswith("pred") else "features"
        s.append(dict(name=name, needs=None, pick=("min:" if kind == "compile" else "max:") + col, select=kind))
    for g in GENERATORS[1:]:
        s.append(dict(name=f"always_{g}", needs=(g,), pick="only", select="none"))
    for g in PAIRS:
        s.append(dict(name=f"pair_{g}_oracle", needs=("mf", g), pick="min:t", select="none"))
        s.append(dict(name=f"pair_{g}_flops", needs=("mf", g), pick="min:log2_flops", select="compile"))
    return s


def evaluate_circuit(g: pd.DataFrame, cost: dict[str, float], specs: list[dict], predict_s: float = 0.0
                     ) -> list[dict]:
    """One row per strategy for one circuit. `g`: its candidate plans; `cost`: planning seconds per generator
    (every generator with a measured time, also those without a timed plan: the pipeline has to run them to
    find out). A strategy whose single generator has no timed plan is left out, and so is one whose score is
    missing for a candidate; a pair whose alternative has no timed plan keeps MinFill and still pays for the
    alternative."""
    gen = g.generator.to_numpy()
    t, se = g.t.to_numpy(float), g.se.to_numpy(float)
    compile_s = g.compile_s.to_numpy(float)
    is_mf = gen == "mf"
    t_mf, t_best = float(t[is_mf][0]), float(t.min())
    fixed_mf = cost["mf"] + float(compile_s[is_mf][0])
    feat = g.features_s.to_numpy(float) if "features_s" in g else np.zeros(len(g))
    out = []
    for s in specs:
        needs = tuple(cost) if s["needs"] is None else s["needs"]
        if len(needs) == 1 and needs[0] not in gen:
            continue
        sub = np.isin(gen, needs)
        kind, _, col = s["pick"].partition(":")
        if kind == "uniform":
            w = sub / sub.sum()
        elif kind == "only":
            w = sub.astype(float)
        else:
            x = g[col].to_numpy(float) * (1 if kind == "min" else -1)
            if np.isnan(x[sub]).any():
                continue
            w = np.zeros(len(g))
            w[sub] = _weights_min(x[sub])
        paid = [cost[k] for k in needs if k in cost]
        if kind == "uniform":  # run one generator, drawn uniformly among those with a plan
            plan_seq = plan_par = float(w @ g.plan_s.to_numpy(float))
        else:
            plan_seq, plan_par = float(np.sum(paid)), float(np.max(paid))
        select = {"none": float(w @ compile_s), "compile": float(compile_s[sub].sum()),
                  "features": float(feat[sub].sum() + predict_s + w @ compile_s)}[s["select"]]
        t_pick = float(w @ t)
        saving = t_mf - t_pick
        row = dict(strategy=s["name"], picked="+".join(gen[w > 0]), candidates=int(sub.sum()), t_mf=t_mf,
                   t_pick=t_pick, saving_s=saving, saving_rel=saving / t_mf, regret_s=t_pick - t_best,
                   se_diff=float(np.sqrt(np.sum((w - is_mf) ** 2 * se**2))), fixed_mf_s=fixed_mf,
                   plan_seq_s=plan_seq, plan_par_s=plan_par, select_s=select,
                   overhead_seq_s=plan_seq + select - fixed_mf, overhead_par_s=plan_par + select - fixed_mf)
        row["nstar_seq"] = break_even(row["overhead_seq_s"], saving)
        row["nstar_par"] = break_even(row["overhead_par_s"], saving)
        out.append(row)
    return out


def evaluate(plans: pd.DataFrame, costs: pd.DataFrame, specs: list[dict], predict_s: float = 0.0) -> pd.DataFrame:
    """`evaluate_circuit` over all circuits, with the circuit's split, family and size."""
    cost = {c: dict(zip(h.generator, h.plan_s)) for c, h in costs.groupby("circuit")}
    rows = []
    for c, g in plans.groupby("circuit", sort=False):
        meta = dict(circuit=c, split=g.split.iloc[0], family=g.family.iloc[0], size_bin=g.size_bin.iloc[0],
                    tensors=float(g.tensors.max()))
        rows += [dict(meta, **r) for r in evaluate_circuit(g, cost[c], specs, predict_s)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- held-out scores

def grouped_folds(groups, k: int = 5, seed: int = 42) -> dict:
    """{group: fold}: the distinct groups shuffled with `seed` and dealt into k folds of near-equal size."""
    groups = np.array(sorted(set(groups)), dtype=object)
    np.random.default_rng(seed).shuffle(groups)
    return {g: f for f, part in enumerate(np.array_split(groups, k)) for g in part}


def out_of_fold(df: pd.DataFrame, score_fold: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray], k: int = 5,
                seed: int = 42, group: str = "circuit") -> np.ndarray:
    """A score for every row from a model that never saw the row's group: for each fold, `score_fold(train,
    test)` gets the rows of the other folds and returns scores for the fold's rows."""
    fold = df[group].map(grouped_folds(df[group], k, seed)).to_numpy()
    out = np.full(len(df), np.nan)
    for f in range(k):
        test = fold == f
        if test.any():
            out[test] = score_fold(df[~test], df[test])
    return out


def ranker_fold(objective: str, max_rounds: int = 300, seed: int = 42, nthread: int = 6):
    """Phase 2b's protocol inside one fold: features z-scored on the training rows (ddof 1), round count by
    grouped 5-fold cross-validation within the training rows, the Notebook 5 parameters. Rows need the model's
    features, `base_id` (the circuit) and `label` (our speedup t_mf / t)."""
    from qctn.rank.data import FEATURES
    from qctn.rank.train import NOTEBOOK, cv_rounds, fit, predict

    cols = FEATURES[objective]

    def score(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        mu, sigma = train[cols].astype(float).mean(), train[cols].astype(float).std(ddof=1).replace(0, 1)
        tr = train.assign(**{c: (train[c].astype(float) - mu[c]) / sigma[c] for c in cols})
        te = test.assign(**{c: (test[c].astype(float) - mu[c]) / sigma[c] for c in cols})
        rounds, _ = cv_rounds(tr, objective, NOTEBOOK[objective], max_rounds, seed=seed, nthread=nthread)
        model = fit(tr, objective, NOTEBOOK[objective], rounds, nthread=nthread)
        return predict(model, te, objective)

    return score


def fit_time_model(ops: np.ndarray, flops: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(a, b, c) of t = a + b * ops + c * flops, non-negative least squares on the relative error
    (as `p4_compare.estimate`, which made the recorded `pred_run_s`)."""
    from scipy.optimize import nnls

    x = np.c_[np.ones(len(t)), ops, flops]
    coef, _ = nnls(x / t[:, None], np.ones(len(t)))
    return coef


def time_model_fold(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    a, b, c = fit_time_model(train.ops.to_numpy(float), 2.0 ** train.log2_flops.to_numpy(float),
                             train.t.to_numpy(float))
    return a + b * test.ops.to_numpy(float) + c * 2.0 ** test.log2_flops.to_numpy(float)


# ---------------------------------------------------------------- summaries

def bootstrap_ci(x: np.ndarray, stat=np.mean, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of `stat` when the circuits are resampled with replacement."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return math.nan, math.nan
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.percentile(stat(x[idx], axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def summarise(picks: pd.DataFrame, by: tuple[str, ...] = ("split", "family", "size_bin"),
              noise_rel: tuple[float, ...] = (0.02, 0.04)) -> pd.DataFrame:
    """Per strategy, over all circuits and by group: seconds saved per contraction and regret, with bootstrap
    intervals over circuits, and the share of circuits whose saving is above the noise (more than two standard
    errors of the repeats, and more than 2% / 4% of the MinFill time, the run-to-run difference)."""
    rows = []
    for group_by in (None, *by):
        for key, g in picks.groupby(["strategy"] + ([group_by] if group_by else []), sort=False):
            s, r, se2 = g.saving_s.to_numpy(), g.saving_rel.to_numpy(), 2 * g.se_diff.to_numpy()
            row = dict(strategy=key[0], group_by=group_by or "all", group=key[1] if group_by else "all",
                       circuits=len(g), t_mf_sum=g.t_mf.sum(), t_pick_sum=g.t_pick.sum(),
                       saving_mean_s=s.mean(), saving_median_s=np.median(s), saving_p90_s=np.percentile(s, 90),
                       saving_max_s=s.max(), saving_rel_mean=r.mean(), saving_rel_median=np.median(r),
                       saving_total_rel=1 - g.t_pick.sum() / g.t_mf.sum(),
                       regret_mean_s=g.regret_s.mean(), regret_median_s=g.regret_s.median(),
                       regret_p90_s=g.regret_s.quantile(0.9), regret_max_s=g.regret_s.max(),
                       faster=float((s > 0).mean()), slower=float((s < 0).mean()),
                       clear=float((s > se2).mean()))
            for thr in noise_rel:
                row[f"clear_{thr:g}"] = float(((s > se2) & (r > thr)).mean())
                row[f"clear_slower_{thr:g}"] = float(((-s > se2) & (r < -thr)).mean())
            row["saving_mean_lo"], row["saving_mean_hi"] = bootstrap_ci(s)
            row["saving_median_lo"], row["saving_median_hi"] = bootstrap_ci(s, np.median)
            row["saving_rel_mean_lo"], row["saving_rel_mean_hi"] = bootstrap_ci(r)
            row["regret_mean_lo"], row["regret_mean_hi"] = bootstrap_ci(g.regret_s.to_numpy())
            rows.append(row)
    return pd.DataFrame(rows)


def break_even_table(picks: pd.DataFrame, repeats: tuple[int, ...] = REPEATS) -> pd.DataFrame:
    """Per strategy and way of running the generators (`seq`: one after another, `par`: side by side, the
    slowest counts): the share of circuits with N* <= N (bootstrap interval over circuits), the median N*, the
    N* of the benchmark as a whole (summed overhead / summed saving), and the whole benchmark's time for N
    contractions of every circuit relative to MinFill alone."""
    rows = []
    for strategy, g in picks.groupby("strategy", sort=False):
        for how in ("seq", "par"):
            ns, over = g[f"nstar_{how}"].to_numpy(), g[f"overhead_{how}_s"].to_numpy()
            fixed_mf = g.fixed_mf_s.to_numpy()
            saved = g.saving_s.sum()
            row = dict(strategy=strategy, run=how, circuits=len(g), overhead_median_s=np.median(over),
                       overhead_mean_s=over.mean(), nstar_median=np.median(ns),
                       nstar_p25=np.percentile(ns, 25), never=float(np.isinf(ns).mean()),
                       nstar_total=break_even(over.sum(), saved))  # all circuits N times each, as one job
            for n in repeats:
                hit = (ns <= n).astype(float)
                row[f"share_n{n}"] = hit.mean()
                row[f"share_n{n}_lo"], row[f"share_n{n}_hi"] = bootstrap_ci(hit)
                total, base = fixed_mf + over + n * g.t_pick.to_numpy(), fixed_mf + n * g.t_mf.to_numpy()
                row[f"time_ratio_n{n}"] = total.sum() / base.sum()
                row[f"time_ratio_median_n{n}"] = np.median(total / base)
            rows.append(row)
    return pd.DataFrame(rows)
