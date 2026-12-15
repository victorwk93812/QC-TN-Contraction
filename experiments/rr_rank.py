"""Residual ranker, question 1: does learning add anything to the calibrated cost model?

    PYTHONPATH=src .venv/bin/python experiments/rr_rank.py [--threads 4] [--sets bench_hyper,bench_dense,...]

Sets of measured plans (from `experiments/rr_data.py`):

- `bench_hyper`    the open benchmark, reference session, hyperindex mode (primary);
- `bench_dense`    its dense blocks (39 sampled circuits);
- `release_hyper`, `release_dense`   the release's plans as timed in the phase 4 full run (secondary).

Predictors of a plan's time (lower is better). Not learned: `flops`; `cm`, the cost model with calibration
`v100_a`; `cm_add`, its plain sum over steps; `cm_b`, calibration `v100_b` (benchmark sets). Learned, each
scored on plans whose circuit (`cv`: 5 folds of circuits) or whose whole family (`lofo`: one family left out at
a time) the model never saw:

- `two`           a + b*steps + c*flops, non-negative least squares on the relative error;
- `paper_ndcg`, `paper_pair`   a ranker of the paper's kind: its features, LambdaMART, Notebook 5 parameters,
                  relevance from our measured times;
- `direct`        trees on log(seconds) from the paper's features, without the cost model;
- `res_level`     cost model x exp(trees on log(measured / cm)) from the cost model's description of the plan
                  and the paper's features: corrects level and order;
- `res_order`     the same with the target centred within each circuit, and the inputs also given as
                  differences from the circuit's mean: corrects the order only;
- `res_order_cost`  `res_order` without the paper's features;
- `rank_cm`       LambdaMART (pairwise) on the inputs of `res_order`.

Writes
- `results/rr_predictions.csv`      per set, plan: measured seconds and every predictor's score, per split;
- `results/rr_ranking.csv.gz`          per set, split, subset (`all` timed plans of a circuit / `std7`: the seven
                                    standard generators' plans), circuit, predictor: `qctn.rank.residual.rank_metrics`;
- `results/rr_ranking_summary.csv`  those summarised over circuits; `rr_ranking_family.csv` by family;
- `results/rr_paired.csv`           pairs of predictors on the same circuits: whose pick is faster beyond the
                                    resolution, on how many circuits;
- `results/rr_accuracy.csv`         relative and absolute error in seconds of the predictors that give seconds;
- `results/rr_levels.csv`           log(measured / cm) split into node, session, circuit and plan;
- `results/rr_noise_floor.csv`      what a second measurement of the same plans achieves, and how the cost
                                    model's errors compare with the measured noise;
- `results/rr_misses.csv`           the circuits where the cost model's pick is resolved from the best plan.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import rr_data  # noqa: E402

from qctn.rank import residual as R  # noqa: E402
from qctn.rank.data import FEATURES  # noqa: E402

RES = ROOT / "results"
SPLITS = ("cv", "lofo")
SETS = ("bench_hyper", "bench_dense", "release_hyper", "release_dense")
SECONDS = ("cm", "cm_add", "cm_b", "two", "direct", "res_level")  # predictors whose score is seconds


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(RES / name, index=False, float_format="%.6g")
    print(f"wrote results/{name}: {len(df)} rows")


def load(name: str) -> pd.DataFrame:
    kind, mode = name.split("_")
    d = rr_data.plans(mode) if kind == "bench" else rr_data.release(mode)
    d = d.assign(set=name)
    if "cm_v100_b" in d:
        d["cm_b"] = d.cm_v100_b
    return d


# ---------------------------------------------------------------- learned predictors

def two_number(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    from scipy.optimize import nnls

    x = np.c_[np.ones(len(train)), train.steps, train.flops]
    coef, _ = nnls(x / train.t.to_numpy()[:, None], np.ones(len(train)))
    return np.c_[np.ones(len(test)), test.steps, test.flops] @ coef


def direct(features, threads):
    """Trees on log(seconds), no cost model."""
    def score(train, test):
        m = R.ResidualModel(list(features), level=True, nthread=threads).fit(train, y=np.log(train.t.to_numpy()))
        return np.exp(m.predict(test))
    return score


def learned(d: pd.DataFrame, by: str, threads: int, seed: int = 42) -> dict[str, np.ndarray]:
    both = R.COST_FEATURES + R.PAPER_FEATURES
    order_in = both + [f"d_{c}" for c in both]
    order_cost = R.COST_FEATURES + [f"d_{c}" for c in R.COST_FEATURES]
    kw = dict(by=by, seed=seed)
    return {
        "two": R.held_out(d, two_number, **kw),
        "paper_ndcg": R.held_out(d, R.ranker_score(FEATURES["ndcg"], "ndcg", nthread=threads), **kw),
        "paper_pair": R.held_out(d, R.ranker_score(FEATURES["pair"], "pair", nthread=threads), **kw),
        "direct": R.held_out(d, direct(R.PAPER_FEATURES + ["log2_flops"], threads), **kw),
        "res_level": R.held_out(d, R.residual_score(both, True, nthread=threads), **kw),
        "res_order": R.held_out(d, R.residual_score(order_in, False, nthread=threads), **kw),
        "res_order_cost": R.held_out(d, R.residual_score(order_cost, False, nthread=threads), **kw),
        "rank_cm": R.held_out(d, R.ranker_score(order_in, "pair", nthread=threads), **kw),
    }


def predictions(d: pd.DataFrame, threads: int) -> pd.DataFrame:
    d = R.centred(d, R.COST_FEATURES + R.PAPER_FEATURES)
    keep = ["set", "circuit", "hash", "family", "tensors", "node", "session", "std7", "configs", "t", "se", "flops",
            "cm", "cm_add", "cm_b", "device_wait", "extrap"]
    out = d[[c for c in keep if c in d]].copy()
    for split in SPLITS:
        by = "circuit" if split == "cv" else "family"
        for name, s in learned(d, by, threads).items():
            out[f"{name}@{split}"] = s
    for seed in (1, 2):  # other folds of circuits, for the two predictors the conclusions rest on
        both = R.COST_FEATURES + R.PAPER_FEATURES
        out[f"res_order@cv_s{seed}"] = R.held_out(d, R.residual_score(both + [f"d_{c}" for c in both], False,
                                                                      nthread=threads), seed=seed)
        out[f"paper_ndcg@cv_s{seed}"] = R.held_out(d, R.ranker_score(FEATURES["ndcg"], "ndcg", nthread=threads),
                                                   seed=seed)
    return out


# ---------------------------------------------------------------- tables

def predictor_columns(P: pd.DataFrame, split: str) -> dict[str, str]:
    """{name: column} of the predictors available for a split."""
    fixed = {c: c for c in ("flops", "cm", "cm_add", "cm_b") if c in P and P[c].notna().any()}
    fixed.update({c.split("@")[0]: c for c in P.columns if c.endswith(f"@{split}")})
    return fixed


def ranking(P: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, d in P.groupby("set", sort=False):
        splits = SPLITS + tuple(f"cv_s{s}" for s in (1, 2))
        for split in splits:
            cols = predictor_columns(d, split)
            if split.startswith("cv_s"):
                cols = {k: v for k, v in cols.items() if "@" in v}
            for subset, g in (("all", d), ("std7", d[d.std7])):
                h = g.rename(columns={v: k for k, v in cols.items()})
                rk = R.rank_table(h, list(cols))
                out.append(rk.assign(set=name, split=split, subset=subset))
    rk = pd.concat(out, ignore_index=True)
    fam = P.drop_duplicates(["set", "circuit"]).set_index(["set", "circuit"]).family
    rk["family"] = [fam[(s, c)] for s, c in zip(rk.set, rk.circuit)]
    return rk


def ranking_summary(rk: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = []
    for key, g in rk.groupby(by, sort=False):
        s = R.rank_summary(g)
        for k, v in zip(by, key):
            s.insert(0, k, v)
        out.append(s)
    cols = by + [c for c in out[0].columns if c not in by]
    return pd.concat(out, ignore_index=True)[cols]


def accuracy(P: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, d in P.groupby("set", sort=False):
        items = [("none", c, d[c]) for c in ("cm", "cm_add", "cm_b") if c in d and d[c].notna().any()]
        # diagnostics fitted on the timings themselves: one factor for the set, per node, per session, per circuit
        r = np.log(d.t / d.cm)
        items.append(("in-sample", "cm x one factor", d.cm * np.exp(r.median())))
        for key in ("node", "session", "circuit"):
            items.append(("in-sample", f"cm x factor per {key}", d.cm * np.exp(r.groupby(d[key]).transform("median"))))
        for split in SPLITS:
            items += [(split, k, d[v]) for k, v in predictor_columns(d, split).items() if "@" in v and k in SECONDS]
        for split, label, x in items:
            rel = (x / d.t - 1).dropna()
            a = rel.abs()
            err = (x - d.t).abs().dropna()
            out.append(dict(set=name, split=split, predictor=label, plans=len(rel), median_abs_rel=a.median(),
                            mean_abs_rel=a.mean(), p90_abs_rel=a.quantile(0.9), max_abs_rel=a.max(),
                            bias_median=rel.median(), within_5=(a <= 0.05).mean(), within_10=(a <= 0.10).mean(),
                            median_abs_ms=1e3 * err.median(), mean_abs_ms=1e3 * err.mean(), sum_abs_s=err.sum()))
    return pd.DataFrame(out)


def levels(P: pd.DataFrame) -> pd.DataFrame:
    """log(measured / cm) = node + session within node + circuit within session + plan within circuit."""
    def robust(x):
        x = np.asarray(x, float)
        return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan

    out = []
    for name, d in P.groupby("set", sort=False):
        for cal in [c for c in ("cm", "cm_b") if c in d and d[c].notna().any()]:
            r = np.log(d.t / d[cal])
            node = r.groupby(d.node).transform("median")
            sess = r.groupby(d.session).transform("median")
            circ = r.groupby(d.circuit).transform("mean")
            parts = {"all plans": r, "node (medians)": node.groupby(d.node).first(),
                     "session within node (medians)": (sess - node).groupby(d.session).first(),
                     "circuit within session (means)": (circ - sess).groupby(d.circuit).first(),
                     "plan within circuit": (r - circ)[d.groupby("circuit").circuit.transform("size") > 1]}
            for label, x in parts.items():
                out.append(dict(set=name, calibration="v100_a" if cal == "cm" else "v100_b", level=label, n=len(x),
                                median=np.median(x), sd=np.std(x, ddof=1) if len(x) > 1 else np.nan,
                                robust_sd=robust(x), p95_abs=np.quantile(np.abs(x - np.median(x)), 0.95)))
            for node_name, x in r.groupby(d.node):
                out.append(dict(set=name, calibration="v100_a" if cal == "cm" else "v100_b", level=f"node {node_name}",
                                n=len(x), median=x.median(), sd=x.std(), robust_sd=robust(x),
                                p95_abs=np.quantile(np.abs(x - x.median()), 0.95)))
    return pd.DataFrame(out)


def pair_errors(d: pd.DataFrame, col: str) -> np.ndarray:
    """Per pair of plans of a circuit: |log of predicted ratio - log of measured ratio|."""
    out = []
    for _, g in d.groupby("circuit", sort=False):
        e = (np.log(g[col]) - np.log(g.t)).to_numpy()
        i, j = np.triu_indices(len(e), 1)
        out.append(np.abs(e[i] - e[j]))
    return np.concatenate(out) if out else np.array([])


def noise_floor(P: pd.DataFrame, draws: int = 200, seed: int = 0) -> pd.DataFrame:
    """Benchmark, hyperindex: what limits ranking. (1) A second measurement in the same block, simulated by
    resampling the measured differences between two timings of one plan; (2) the second session's times as a
    predictor of the reference session's, on the circuits it has, with the other predictors on the same plans;
    (3) the cost model's error in the ratio of two plans' times against the same quantity for two timings."""
    d = P[P.set == "bench_hyper"]
    rows = []

    def add(what, subset, rk):
        s = R.rank_summary(rk)
        for r in s.to_dict("records"):
            rows.append(dict(what=what, subset=subset, **r))

    # (1) same block
    rng = np.random.default_rng(seed)
    noise = rr_data.noise_pairs("hyper")
    for subset, g in (("all", d), ("std7", d[d.std7])):
        sims = []
        for _ in range(draws):
            g2 = g.assign(remeasured=g.t * (1 + rng.choice(noise, len(g)) * rng.choice([-1.0, 1.0], len(g))))
            sims.append(R.rank_summary(R.rank_table(g2, ["remeasured"])))
        m = pd.concat(sims).groupby("predictor").mean(numeric_only=True).reset_index()
        for r in m.to_dict("records"):
            rows.append(dict(what=f"second timing in the same block (simulated, mean of {draws} draws)", subset=subset, **r))
    # (2) the second session
    s2 = d.merge(rr_data.second_session("hyper"), on=["circuit", "hash"], how="inner")
    cols = {"second_session": "t_s2", **predictor_columns(d, "cv")}
    for subset, g in (("all", s2), ("std7", s2[s2.std7])):
        add("second session (other nodes), same plans", subset,
            R.rank_table(g.rename(columns={v: k for k, v in cols.items()}), list(cols)))
    out = pd.DataFrame(rows)
    # (3) pair errors against pair noise
    q = (0.5, 0.9, 0.95, 0.99)
    extra = []
    for label, x in (("two timings of one plan, same block", np.abs(noise)),
                     ("cost model, pairs of plans of a circuit", pair_errors(d, "cm")),
                     ("cost model + res_order (cv)", pair_errors(d, "res_order@cv")),
                     ("cost model + res_order (lofo)", pair_errors(d, "res_order@lofo")),
                     ("cost model, pairs among the seven standard plans", pair_errors(d[d.std7], "cm")),
                     ("flops, pairs of plans of a circuit", pair_errors(d, "flops"))):
        extra.append(dict(what="error in the ratio of two times", subset=label, circuits=len(x),
                          **{f"q{int(100 * k)}": np.quantile(x, k) for k in q},
                          below_resolution=float((x <= R.RESOLUTION).mean())))
    return pd.concat([out, pd.DataFrame(extra)], ignore_index=True)


PAIRS = (("cm", "flops"), ("cm", "paper_ndcg"), ("cm", "direct"), ("res_order", "cm"), ("res_order_cost", "cm"),
         ("res_level", "cm"), ("rank_cm", "cm"), ("cm_b", "cm"), ("cm", "cm_add"))


def paired(rk: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Two predictors on the same circuits: on how many the first one's pick is faster than the second's by
    more than the resolution, and the reverse (two-sided sign test on those), and the difference in mean
    regret with a bootstrap interval over circuits."""
    from scipy.stats import binomtest

    out = []
    rng = np.random.default_rng(seed)
    for (name, split, subset), g in rk[rk.split.isin(SPLITS)].groupby(["set", "split", "subset"], sort=False):
        t = g.assign(t_pick=g.best_s * (1 + g.regret_rel)).pivot(index="circuit", columns="predictor", values="t_pick")
        reg = g.pivot(index="circuit", columns="predictor", values="regret_rel")
        for a, b in PAIRS:
            if a not in t or b not in t:
                continue
            ok = t[[a, b]].dropna().index
            ta, tb = t.loc[ok, a].to_numpy(), t.loc[ok, b].to_numpy()
            wins, losses = int((tb / ta - 1 > R.RESOLUTION).sum()), int((ta / tb - 1 > R.RESOLUTION).sum())
            diff = (reg.loc[ok, a] - reg.loc[ok, b]).to_numpy()
            idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
            lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
            out.append(dict(set=name, split=split, subset=subset, first=a, second=b, circuits=len(ok),
                            first_faster=wins, second_faster=losses, same_within_resolution=len(ok) - wins - losses,
                            sign_test_p=binomtest(wins, wins + losses).pvalue if wins + losses else np.nan,
                            regret_diff_mean=diff.mean(), regret_diff_lo=lo, regret_diff_hi=hi,
                            seconds_diff_sum=float((ta - tb).sum())))
    return pd.DataFrame(out)


def misses(P: pd.DataFrame, rk: pd.DataFrame) -> pd.DataFrame:
    """Benchmark, hyperindex, all plans: circuits where the cost model's pick is slower than the best plan by
    more than the resolution, with what the other predictors pick there."""
    d = P[P.set == "bench_hyper"]
    r = rk[(rk.set == "bench_hyper") & (rk.subset == "all") & (rk.split == "cv")]
    wide = r.pivot(index="circuit", columns="predictor", values="regret_rel")
    bad = wide[wide.cm > R.RESOLUTION].sort_values("cm", ascending=False)
    rows = []
    for c, w in bad.iterrows():
        g = d[d.circuit == c]
        pick, best = g.loc[g.cm.idxmin()], g.loc[g.t.idxmin()]
        rows.append(dict(circuit=c, family=g.family.iloc[0], plans=len(g), best_s=best.t, best_configs=best.configs,
                         cm_pick_configs=pick.configs, cm_pick_s=pick.t, regret_cm=w.cm, regret_flops=w.flops,
                         regret_res_order_cv=w.res_order, regret_paper_ndcg_cv=w.paper_ndcg,
                         pick_err=np.log(pick.t / pick.cm) - np.log(g.t / g.cm).mean(),
                         best_err=np.log(best.t / best.cm) - np.log(g.t / g.cm).mean(),
                         best_device_wait=best.device_wait, pick_device_wait=pick.device_wait,
                         best_extrap=best.extrap, pick_extrap=pick.extrap))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--reuse", action="store_true", help="read results/rr_predictions.csv instead of refitting")
    a = ap.parse_args(argv)
    if min(a.threads, 8) != a.threads:
        raise SystemExit("at most 8 threads")
    if a.reuse:
        P = pd.read_csv(RES / "rr_predictions.csv")
    else:
        P = pd.concat([predictions(load(s), a.threads) for s in a.sets.split(",")], ignore_index=True)
        write(P, "rr_predictions.csv")
    rk = ranking(P)
    write(rk, "rr_ranking.csv.gz")
    rs = ranking_summary(rk, ["set", "split", "subset"])
    write(rs, "rr_ranking_summary.csv")
    write(ranking_summary(rk[rk.split.isin(SPLITS)], ["set", "split", "subset", "family"]), "rr_ranking_family.csv")
    write(paired(rk), "rr_paired.csv")
    acc = accuracy(P)
    write(acc, "rr_accuracy.csv")
    write(levels(P), "rr_levels.csv")
    if "bench_hyper" in set(P.set):
        write(noise_floor(P), "rr_noise_floor.csv")
        write(misses(P, rk), "rr_misses.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    show = ["set", "split", "subset", "predictor", "circuits", "spearman_median", "same_best", "tie_best",
            "regret_rel_mean", "regret_res_rel_mean", "regret_s_sum", "regret_res_s_sum"]
    print(rs[rs.split.isin(SPLITS)][show].round(4).to_string(index=False))
    print(acc.round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
