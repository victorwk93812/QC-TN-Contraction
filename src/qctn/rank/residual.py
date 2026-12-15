"""A learned model on what the calibrated cost model gets wrong.

The cost model (`qctn.cost`) predicts a plan's run time in seconds from a calibration. This module asks whether
anything learned from measured timings improves on it:

- `cost_inputs` describes a plan through the cost model's own prediction: seconds per group of terms, how much
  the host and the device overlap, the largest step, the part of the time in steps beyond the calibration grid;
- `paper_inputs` gives the paper's 18 plan features for a plan of ours (from ranks, as `qctn.features`);
- `ResidualModel` fits gradient-boosted trees on log(measured / predicted). The target can be taken as it is
  (`level=True`: it then holds the session's and the node's speed, which no plan feature can know) or centred
  within each circuit (`level=False`: only what changes the order of a circuit's plans is left);
- `held_out` scores every row with a model that never saw the row's group (folds of circuits, or one family
  left out at a time);
- `rank_metrics` compares a predicted order with the measured times of one circuit, with and without counting
  differences below the benchmark's resolution as ties.

Used by `experiments/rr_*.py`; results in `src/notes/ext-residual-ranker.md`.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from qctn.features import FEATURE_NAMES, features_from_ranks

RESOLUTION = 0.027  # two plans timed in one block differ beyond the noise above this (results/bench_noise.csv)
# The calibration grid (`qctn.cost.calibration`) stops at 2^26 elements per array and 2^36 multiply-adds per step.
GRID_ELEMENTS = 1 << 26
GRID_FLOPS = 1 << 36

# cost-model terms -> the groups the residual model sees (shares of the plan's additive time)
GROUPS = ("call", "axes", "copy_fix", "after_blas", "copy_el", "copy_wide", "mul_el", "mul_wide", "gemm_flops",
          "gemm_el", "thin", "nditer")
ROUTES = ("es.mul", "es.matmul", "es.bmatmul", "es.scalar", "es.nditer", "td.gemm", "td.inner", "td.scalar")


def term_group(term: str) -> str:
    """The group of a cost-model term (`qctn.cost.terms`)."""
    route, _, name = term.rpartition(":")
    if name == "call":
        return "call"
    if name == "axes":
        return "axes"
    if name == "after_blas":
        return "after_blas"
    if name == "thin_el":
        return "thin"
    if route == "nditer":
        return "nditer"
    if route == "copy":
        return "copy_wide" if name == "el_wide" else "copy_el"
    if route == "mul":
        return "mul_wide" if name == "el_wide" else "mul_el"
    if name in ("copy", "swap"):
        return "copy_fix"  # <route>:copy, <route>:swap: the fixed cost of gathering an operand
    if name in ("flops", "flops_1t"):
        return "gemm_flops"
    return "gemm_el"  # operand, result and batch counts of the matrix products, and the dot product


def cost_inputs(model, unique: Sequence, index) -> dict[str, float]:
    """What the cost model says about one plan, as numbers a learner can use.

    `unique`, `index`: the plan's steps as `CostModel.sequence` takes them (step k is `unique[index[k]]`).

    - `cm`: predicted seconds (the pipeline recursion); `cm_add`: the plain sum over steps;
    - `overlap`: 1 - cm / cm_add, the part of the additive time hidden by host and device working at once;
    - `host_share`: host seconds / additive; `device_wait`: the part of `cm` beyond the host's own time;
    - `sh_<group>`: seconds of each group of terms / additive (`GROUPS`);
    - `rt_<route>`: share of the steps taking each route;
    - `top1`, `top5pct`: share of `cm` added by the largest step / by the largest 5% of the steps;
    - `extrap`: share of `cm` added by steps beyond the calibration grid (`GRID_ELEMENTS`, `GRID_FLOPS`);
    - `steps`, `unique_steps`, `log2_flops`, `log2_max_step` (flops of the largest step).
    """
    from qctn.cost.terms import path

    index = np.asarray(index, dtype=np.intp)
    unique = list(unique)
    pred = model.sequence(unique, index)
    counts = np.bincount(index, minlength=len(unique)).astype(float)
    groups = dict.fromkeys(GROUPS, 0.0)
    routes = dict.fromkeys(ROUTES, 0.0)
    base_host = 0.0
    flops = np.zeros(len(unique))
    beyond = np.zeros(len(unique), bool)
    for k, s in enumerate(unique):
        for term, (h, w) in model.step_terms(s).items():
            groups[term_group(term)] += counts[k] * (h + w)
            base_host += counts[k] * h
        routes[path(s, model.library)] += counts[k]
        flops[k] = float(s.flops)
        beyond[k] = s.flops > GRID_FLOPS or max(s.size(s.a), s.size(s.b), s.size(s.c)) > GRID_ELEMENTS
    groups["after_blas"] += float(pred.host.sum()) - base_host  # the one term `sequence` adds by position
    add, sec, n = pred.additive, pred.seconds, len(index)
    contrib = pred.contributions
    top = np.sort(contrib)[::-1]
    out = dict(cm=sec, cm_add=add, overlap=1.0 - sec / add if add else 0.0,
               host_share=float(pred.host.sum()) / add if add else 0.0,
               device_wait=max(0.0, 1.0 - float(pred.host.sum()) / sec) if sec else 0.0,
               top1=float(top[0]) / sec if n and sec else 0.0,
               top5pct=float(top[: max(1, round(0.05 * n))].sum()) / sec if n and sec else 0.0,
               extrap=float(contrib[beyond[index]].sum()) / sec if n and sec else 0.0,
               steps=float(n), unique_steps=float(len(unique)),
               log2_flops=float(np.log2((flops * counts).sum())) if n else 0.0,
               log2_max_step=float(np.log2(flops.max())) if n else 0.0)
    out.update({f"sh_{g}": v / add if add else 0.0 for g, v in groups.items()})
    out.update({f"rt_{r}": v / n if n else 0.0 for r, v in routes.items()})
    return out


COST_FEATURES = (["overlap", "host_share", "device_wait", "top1", "top5pct", "extrap", "steps", "unique_steps",
                  "log2_flops", "log2_max_step", "log2_cm"] + [f"sh_{g}" for g in GROUPS]
                 + [f"rt_{r}" for r in ROUTES])
PAPER_FEATURES = list(FEATURE_NAMES)


def paper_inputs(tn, steps) -> dict[str, float]:
    """The paper's 18 features of a plan of ours: `steps` are (a, b, c) names on `tn` (index counts as ranks,
    as `qctn.plans.generators.to_authors_plan` writes them)."""
    live = {t: set(ix) for t, ix in tn.tensors.items()}
    ra, rb, rc = [], [], []
    for a, b, c in steps:
        A, B = live.pop(a), live.pop(b)
        C = A ^ B
        live[c] = C
        ra.append(len(A))
        rb.append(len(B))
        rc.append(len(C))
    return features_from_ranks(ra, rb, rc)


# ------------------------------------------------------------------------------------------------ learning

PARAMS = {"objective": "reg:squarederror", "eta": 0.05, "max_depth": 3, "min_child_weight": 5, "subsample": 0.8,
          "colsample_bytree": 0.8, "lambda": 1.0, "seed": 42}
ROUNDS = 200


def centred(df: pd.DataFrame, cols: Sequence[str], group: str = "circuit") -> pd.DataFrame:
    """`d_<col>` = col minus its mean over the row's group: how a plan differs from its circuit's other plans."""
    cols = list(cols)
    d = df[cols] - df.groupby(group, sort=False)[cols].transform("mean")
    return pd.concat([df, d.add_prefix("d_")], axis=1)


def target(df: pd.DataFrame, measured: str = "t", predicted: str = "cm") -> np.ndarray:
    """log(measured / predicted) per plan."""
    return np.log(df[measured].to_numpy(float) / df[predicted].to_numpy(float))


@dataclass
class ResidualModel:
    """Trees on log(measured / predicted). `level=False`: the target is centred within each circuit before
    fitting, so the model only learns how plans of one circuit differ, and its output is a correction to the
    order, not to the level."""
    features: list[str]
    level: bool = True
    params: dict = field(default_factory=lambda: dict(PARAMS))
    rounds: int = ROUNDS
    nthread: int = 8
    booster: object = None

    def fit(self, df: pd.DataFrame, y=None, group: str = "circuit") -> "ResidualModel":
        import xgboost as xgb

        y = target(df) if y is None else np.asarray(y, float)
        if not self.level:
            y = y - pd.Series(y).groupby(df[group].to_numpy()).transform("mean").to_numpy()
        dm = xgb.DMatrix(df[self.features].to_numpy(float), label=y)
        self.booster = xgb.train({**self.params, "nthread": self.nthread, "base_score": float(np.mean(y))}, dm,
                                 self.rounds)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted log(measured / predicted)."""
        import xgboost as xgb

        return self.booster.predict(xgb.DMatrix(df[self.features].to_numpy(float)))

    def seconds(self, df: pd.DataFrame, predicted: str = "cm") -> np.ndarray:
        """The cost model's seconds, corrected."""
        return df[predicted].to_numpy(float) * np.exp(self.predict(df))


def folds(groups, k: int = 5, seed: int = 42) -> dict:
    """{group: fold}: the distinct groups shuffled with `seed` and dealt into k folds of near-equal size (the
    same rule as the full-process analysis)."""
    g = np.array(sorted(set(groups)), dtype=object)
    np.random.default_rng(seed).shuffle(g)
    return {x: f for f, part in enumerate(np.array_split(g, k)) for x in part}


def held_out(df: pd.DataFrame, score: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray], by: str = "circuit",
             k: int = 5, seed: int = 42) -> np.ndarray:
    """A score for every row from a model that never saw the row's group. `by="circuit"`: k folds of circuits;
    any other column (`"family"`): every value of it is left out once. `score(train, test)` returns the scores
    of the test rows."""
    key = df[by].map(folds(df[by], k, seed)).to_numpy() if by == "circuit" else df[by].to_numpy()
    out = np.full(len(df), np.nan)
    for f in pd.unique(key):
        test = key == f
        if test.all():
            raise ValueError(f"only one {by}: nothing to train on")
        out[test] = score(df[~test], df[test])
    return out


def residual_score(features: Sequence[str], level: bool, **kw) -> Callable:
    """`held_out` scorer: fit a `ResidualModel` on the training rows, return corrected seconds for the test rows."""
    def score(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        return ResidualModel(list(features), level, **kw).fit(train).seconds(test)
    return score


def ranker_score(features: Sequence[str], objective: str = "ndcg", rounds: int | None = None, nthread: int = 8,
                 seed: int = 42) -> Callable:
    """`held_out` scorer for a ranker of the paper's kind (LambdaMART, Notebook 5 parameters) on any feature
    list: z-score on the training rows, relevance grades from the measured times within each circuit (0 for
    the slowest plan), round count by grouped cross-validation within the training rows unless `rounds` is
    given. Returns minus the ranker's score, so that lower is better for every predictor in this module."""
    import xgboost as xgb

    from qctn.rank.train import NOTEBOOK

    features = list(features)
    params = {**NOTEBOOK[objective], "nthread": nthread}

    def matrix(d: pd.DataFrame, mu, sigma, label: bool):
        d = d.sort_values("circuit", kind="stable")
        dm = xgb.DMatrix(((d[features].astype(float) - mu) / sigma).to_numpy())
        if label:
            grade = d.groupby("circuit", sort=False).t.transform(lambda s: np.argsort(np.argsort(-s.to_numpy())))
            dm.set_label(grade.to_numpy())
            dm.set_group(d.groupby("circuit", sort=False).size().to_numpy())
        return dm, d.index

    def scaler(d):
        x = d[features].astype(float)
        return x.mean(), x.std(ddof=1).replace(0, 1).fillna(1)

    def choose_rounds(train, max_rounds=300):
        fold = train.circuit.map(folds(train.circuit, 5, seed)).to_numpy()
        logs = []
        for f in range(5):
            tr, va = train[fold != f], train[fold == f]
            mu, sigma = scaler(tr)
            log: dict = {}
            xgb.train(params, matrix(tr, mu, sigma, True)[0], max_rounds,
                      evals=[(matrix(va, mu, sigma, True)[0], "v")], evals_result=log, verbose_eval=False)
            logs.append(log["v"]["ndcg@3"])
        return int(np.argmax(np.mean(logs, axis=0))) + 1

    def score(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        n = rounds or choose_rounds(train)
        mu, sigma = scaler(train)
        model = xgb.train(params, matrix(train, mu, sigma, True)[0], n)
        dm, idx = matrix(test, mu, sigma, False)
        return -pd.Series(model.predict(dm), index=idx).reindex(test.index).to_numpy()

    return score


# ------------------------------------------------------------------------------------------------ metrics

def rank_metrics(t, score, resolution: float = RESOLUTION) -> dict[str, float]:
    """One circuit: measured times `t` against a predictor `score` (lower is better; ties share the pick).

    `spearman`; `same_best`: the pick is the fastest plan; `tie_best`: the pick is within `resolution` of the
    fastest (not distinguishable from it in one block); `regret_s`, `regret_rel`: time of the pick over the
    fastest; `regret_res_s`, `regret_res_rel`: the same with picks inside the resolution counted as zero."""
    from scipy.stats import spearmanr

    t, score = np.asarray(t, float), np.asarray(score, float)
    best = t.min()
    w = (score == score.min()).astype(float)
    w = w / w.sum()
    pick = float(w @ t)
    rho = np.nan
    if len(t) > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = float(spearmanr(score, t).statistic)
    rel = pick / best - 1.0
    tie = rel <= resolution
    return dict(plans=len(t), spearman=rho, same_best=float(w[t == best].sum()), tie_best=float(tie),
                regret_s=pick - best, regret_rel=rel, regret_res_s=0.0 if tie else pick - best,
                regret_res_rel=0.0 if tie else rel, spread=t.max() / best, best_s=best)


def rank_table(df: pd.DataFrame, predictors: Sequence[str], measured: str = "t", group: str = "circuit",
               resolution: float = RESOLUTION, min_plans: int = 2) -> pd.DataFrame:
    """`rank_metrics` per circuit and predictor (circuits with at least `min_plans` plans and no missing score)."""
    rows = []
    for c, g in df.groupby(group, sort=False):
        if len(g) < min_plans:
            continue
        for p in predictors:
            x = g[p].to_numpy(float)
            if np.isnan(x).any():
                continue
            rows.append(dict(circuit=c, predictor=p, **rank_metrics(g[measured].to_numpy(float), x, resolution)))
    return pd.DataFrame(rows)


def rank_summary(rk: pd.DataFrame, min_plans: int = 3) -> pd.DataFrame:
    """Per predictor: Spearman over circuits with at least `min_plans` plans; picks and regret over all."""
    rows = []
    for p, g in rk.groupby("predictor", sort=False):
        s = g[g.plans >= min_plans]
        tot = g.regret_s.sum()
        rows.append(dict(predictor=p, circuits=len(g), spearman_circuits=len(s), spearman_median=s.spearman.median(),
                         spearman_mean=s.spearman.mean(), same_best=g.same_best.mean(), tie_best=g.tie_best.mean(),
                         regret_rel_mean=g.regret_rel.mean(), regret_rel_median=g.regret_rel.median(),
                         regret_rel_max=g.regret_rel.max(), regret_s_sum=tot,
                         regret_res_rel_mean=g.regret_res_rel.mean(), regret_res_s_sum=g.regret_res_s.sum(),
                         regret_below_res=1.0 - g.regret_res_s.sum() / tot if tot else np.nan))
    return pd.DataFrame(rows)
