"""Cost model: evaluate calibrations against measured plan times.

    PYTHONPATH=src .venv/bin/python experiments/cm_eval.py

Reads the calibrations `results/cm_cal_*.json`, the plans' steps (`results/raw/cm/plans`, `plans_seeded`, from
`cm_plans.py`), and the measured times: the full run on the V100 (`results/p4full_timing.csv`) and the sessions of
`cm_session.py` (`results/cm_time_<name>.csv`). A *set* is one backend's measured plans with the calibration
`<backend>_a`:

- `v100_full`  the full run (CuPy, Tesla V100, four nodes, a month before the calibration). Hyperindex RQC
               plans are left out: the full run didn't record the gate draw, so their steps can't be rebuilt;
- `v100_same`  a sample of circuits timed on the V100 right after calibration `v100_a`, same node and job, RQC
               with a recorded draw;
- `cpu8_same`  a sample of circuits on NumPy with 8 threads, right after calibration `cpu8_a`.

Predictors of a plan's run time: `cm` (the cost model), `cm_add` (its additive upper bound), `flops` (ranking
only), `two_in` (a + b*steps + c*flops fitted on the set's own timings, per mode: in-sample), `two_cv` (the same
with the plan's circuit held out, 5 folds by circuit), `two_small` (the small run's fit, `pred_run_s` of the
full run; `v100_full` only), `cm_other` (the other machine's calibration: transfer), and on `v100_full`
`cm_scaled`: `cm` times one factor per node and mode, the median of measured / predicted there. That factor is
fitted on the timings, so `cm_scaled` is a diagnostic of how much of the error is a node's speed, not a
prediction.

Writes
- `results/cm_predictions.csv`      one row per set, plan and mode: measured mean / median / min, predictions;
- `results/cm_accuracy.csv`         relative error of each predictor by set, mode and group (all, family, size);
- `results/cm_ranking.csv`          per set, circuit, mode and predictor: plans, Spearman with the measured
                                    times, same best plan, regret in seconds and relative, spread max/min;
- `results/cm_ranking_summary.csv`  those summarised by set, mode and predictor (circuits with >= 3 plans);
- `results/cm_split_half.csv`       ceiling for ranking on the full run: odd against even repeats;
- `results/cm_calibrations.csv`     every calibration (second run, shorter ones, the other machine's) on its
                                    backend's sets: time taken, accuracy, ranking, difference from `_a`;
- `results/cm_terms.csv`            the prices of every calibration;
- `results/cm_nodes.csv`            `v100_full`: measured / predicted by node and mode.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
RES = ROOT / "results"
RAW = RES / "raw" / "cm"
SIZE_BINS = [0, 500, 1000, 2500, np.inf]
SIZE_LABELS = ["<=500", "501-1000", "1001-2500", ">2500"]
PREDICTORS = ("cm", "cm_add", "cm_scaled", "two_in", "two_cv", "two_small", "cm_other", "flops")


# ---------------------------------------------------------------- inputs

def load_plans(folder: Path) -> dict:
    """{(plan, mode): row} from `cm_plans.py`'s cache."""
    import cm_plans

    return {(r["plan"], r["mode"]): r for r in cm_plans.load(folder) if "steps" in r}


def predict(model, row) -> tuple[float, float]:
    """(pipeline seconds, additive seconds) of a cached plan under `model`."""
    p = model.sequence(*row["steps"][model.library])
    return p.seconds, p.additive


def measured_full() -> pd.DataFrame:
    t = pd.read_csv(RES / "p4full_timing.csv")
    t = t[t.status == "ok"]
    return t[["plan", "circuit", "generator", "mode", "family", "tensors", "ops", "log2_flops", "mean", "median",
              "min", "cv", "node", "pred_run_s"]].rename(columns={"pred_run_s": "two_small"})


def measured_session(name: str, min_repeats: int = 5) -> pd.DataFrame:
    from p4full_compare import family

    t = pd.read_csv(RES / f"cm_time_{name}.csv")
    t = t[t.status.isin(["ok", "budget"]) & (t.n >= min_repeats)]
    full = pd.read_csv(RES / "p4full_timing.csv").drop_duplicates("plan").set_index("plan")
    t["tensors"] = t.plan.map(full.tensors)
    t["family"] = t.circuit.map({c: family(c) for c in t.circuit.unique()})
    return t[["plan", "circuit", "generator", "mode", "family", "tensors", "ops", "log2_flops", "mean", "median",
              "min", "cv", "node"]]


# ---------------------------------------------------------------- predictors

def two_number(df: pd.DataFrame) -> pd.DataFrame:
    """a + b*steps + c*flops by non-negative least squares on relative error, per mode: fitted on all plans
    (`two_in`) and with each circuit held out (`two_cv`, 5 folds by circuit)."""
    df = df.copy()
    df["two_in"] = np.nan
    df["two_cv"] = np.nan
    for _, g in df.groupby("mode"):
        x = np.c_[np.ones(len(g)), g.ops, 2.0 ** g.log2_flops]
        y = g["mean"].to_numpy()
        coef, _ = nnls(x / y[:, None], np.ones(len(g)))
        df.loc[g.index, "two_in"] = x @ coef
        circuits = sorted(g.circuit.unique())
        fold = {c: i % 5 for i, c in enumerate(np.random.default_rng(0).permutation(circuits))}
        f = g.circuit.map(fold).to_numpy()
        cv = np.empty(len(g))
        for k in range(5):
            tr = f != k
            c, _ = nnls(x[tr] / y[tr, None], np.ones(tr.sum()))
            cv[~tr] = x[~tr] @ c
        df.loc[g.index, "two_cv"] = cv
    return df


def build_set(name: str, meas: pd.DataFrame, plans: dict, model, other=None) -> tuple[pd.DataFrame, dict]:
    rows, dropped = [], {}
    for r in meas.itertuples(index=False):
        p = plans.get((r.plan, r.mode))
        same = p is not None and p["ops"] == r.ops and abs(p["log2_flops"] - r.log2_flops) < 1e-6
        if not same:
            key = (r.mode, "no steps" if p is None else "other program")
            dropped[key] = dropped.get(key, 0) + 1
            continue
        cm, add = predict(model, p)
        d = dict(r._asdict(), set=name, cm=cm, cm_add=add, flops=2.0 ** r.log2_flops)
        if other is not None:
            d["cm_other"] = predict(other, p)[0]
        rows.append(d)
    df = pd.DataFrame(rows)
    df["size"] = pd.cut(df.tensors, SIZE_BINS, labels=SIZE_LABELS).astype(str)
    return two_number(df), dropped


# ---------------------------------------------------------------- metrics

def accuracy(df: pd.DataFrame, predictors) -> pd.DataFrame:
    out = []
    for (s, mode), g in df.groupby(["set", "mode"]):
        groups = [("all", "all", g)] + [("family", k, h) for k, h in g.groupby("family")] + [
            ("size", k, h) for k, h in g.groupby("size")]
        for by, key, h in groups:
            for p in predictors:
                if p not in h or h[p].isna().all():
                    continue
                rel = (h[p] / h["mean"] - 1).dropna()
                a = rel.abs()
                out.append(dict(set=s, mode=mode, group_by=by, group=key, predictor=p, plans=len(rel),
                                median_abs_rel=a.median(), mean_abs_rel=a.mean(), p90_abs_rel=a.quantile(0.9),
                                max_abs_rel=a.max(), bias_median=rel.median(), within_5=(a <= 0.05).mean(),
                                within_10=(a <= 0.10).mean(), within_20=(a <= 0.20).mean()))
    return pd.DataFrame(out)


def ranking(df: pd.DataFrame, predictors) -> pd.DataFrame:
    out = []
    for (s, c, mode), g in df.groupby(["set", "circuit", "mode"]):
        if len(g) < 2:
            continue
        t = g["mean"].to_numpy()
        best = t.min()
        meta = dict(set=s, circuit=c, mode=mode, family=g.family.iloc[0], size=g["size"].iloc[0], plans=len(g),
                    spread=t.max() / best, best_s=best, regret_random=float(np.mean(t / best - 1)),
                    noise_cv=float(g.cv.median()))
        for p in predictors:
            if p not in g or g[p].isna().any():
                continue
            x = g[p].to_numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rho = spearmanr(x, t).statistic
            pick = t[int(np.argmin(x))]
            out.append(dict(meta, predictor=p, spearman=rho, same_best=bool(pick == best), regret_s=pick - best,
                            regret_rel=pick / best - 1))
    return pd.DataFrame(out)


def ranking_summary(rk: pd.DataFrame, min_plans: int = 3) -> pd.DataFrame:
    rk = rk[rk.plans >= min_plans]
    out = []
    for by in (None, "family", "size"):
        keys = ["set", "mode", "predictor"] + ([by] if by else [])
        for k, g in rk.groupby(keys):
            d = dict(zip(keys, k))
            out.append(dict(set=d["set"], mode=d["mode"], group_by=by or "all", group=d.get(by, "all"),
                            predictor=d["predictor"], circuits=len(g), plans=int(g.plans.sum()),
                            spearman_median=g.spearman.median(), spearman_mean=g.spearman.mean(),
                            same_best=g.same_best.mean(), regret_rel_mean=g.regret_rel.mean(),
                            regret_rel_median=g.regret_rel.median(), regret_s_mean=g.regret_s.mean(),
                            regret_s_sum=g.regret_s.sum(), regret_random_mean=g.regret_random.mean(),
                            spread_median=g.spread.median()))
    return pd.DataFrame(out)


def split_half(run: Path, df: pd.DataFrame) -> pd.DataFrame:
    """Ceiling for the full run's ranking: per plan, the mean of the even repeats as a predictor of the mean of
    the odd ones (same columns as `ranking`)."""
    rows = []
    for p in sorted((run / "circuits").glob("*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            t = np.asarray(r.get("times") or [], float)
            if len(t) >= 10:
                rows.append(dict(plan=r["plan"], mode=r["mode"], half_a=t[0::2].mean(), half_b=t[1::2].mean()))
    d = df.merge(pd.DataFrame(rows), on=["plan", "mode"], how="inner")
    out = []
    for (s, c, mode), g in d.groupby(["set", "circuit", "mode"]):
        if len(g) < 3:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = spearmanr(g.half_a, g.half_b).statistic
        tb = g.half_b.to_numpy()
        pick = tb[int(np.argmin(g.half_a.to_numpy()))]
        out.append(dict(set=s, circuit=c, mode=mode, plans=len(g), spearman=rho, same_best=bool(pick == tb.min()),
                        regret_rel=pick / tb.min() - 1))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main

def main(argv=None):
    from qctn.cost import load
    from qctn.paths import external_dir

    cal = {p.stem[len("cm_cal_"):]: load(p) for p in sorted(RES.glob("cm_cal_*.json"))}
    plans = load_plans(RAW / "plans")
    seeded = load_plans(RAW / "plans_seeded") if (RAW / "plans_seeded").is_dir() else {}
    v100, cpu = cal.get("v100_a"), cal.get("cpu8_a")
    sets, sources, dropped = [], {}, {}

    def add(name, meas, src, model, other):
        df, drop = build_set(name, meas, src, model, other)
        sets.append(df)
        sources[name] = src
        dropped[name] = drop

    if v100 is not None:
        add("v100_full", measured_full(), plans, v100, cpu)
        if (RES / "cm_time_v100_a.csv").exists():
            add("v100_same", measured_session("v100_a"), seeded, v100, cpu)
    if cpu is not None and (RES / "cm_time_cpu8_a.csv").exists():
        add("cpu8_same", measured_session("cpu8_a"), seeded, cpu, v100)
    df = pd.concat(sets, ignore_index=True)
    print("plans left out:", dropped)
    # per-node factor on the full run (diagnostic)
    df["cm_scaled"] = np.nan
    full = df.set == "v100_full"
    if full.any():
        ratio = (df["mean"] / df.cm)[full]
        fac = ratio.groupby([df.node[full], df["mode"][full]]).transform("median")
        df.loc[full, "cm_scaled"] = df.cm[full] * fac
        nodes = df[full].assign(ratio=ratio).groupby(["node", "mode"]).ratio.agg(
            plans="size", median="median", q10=lambda x: x.quantile(0.1), q90=lambda x: x.quantile(0.9))
        nodes.reset_index().to_csv(RES / "cm_nodes.csv", index=False)
        print(nodes.round(3).to_string())
    predictors = [p for p in PREDICTORS if p in df and df[p].notna().any()]
    cols = ["set", "plan", "circuit", "generator", "mode", "family", "size", "tensors", "ops", "log2_flops", "node",
            "mean", "median", "min", "cv"] + predictors
    df[cols].to_csv(RES / "cm_predictions.csv", index=False)
    acc = accuracy(df, [p for p in predictors if p != "flops"])
    acc.to_csv(RES / "cm_accuracy.csv", index=False)
    rk = ranking(df, predictors)
    rk.to_csv(RES / "cm_ranking.csv", index=False)
    rs = ranking_summary(rk)
    rs.to_csv(RES / "cm_ranking_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(acc[acc.group_by == "all"].round(4).to_string(index=False))
    print(rs[rs.group_by == "all"].round(4).to_string(index=False))
    # ceiling from the repeats of the full run
    main_raw = external_dir().parent / "results" / "raw" / "p4full" / "run1"
    if main_raw.is_dir() and full.any():
        sh = split_half(main_raw, df[full])
        sh.to_csv(RES / "cm_split_half.csv", index=False)
        print(sh.groupby("mode").agg(circuits=("circuit", "size"), spearman_median=("spearman", "median"),
                                     spearman_mean=("spearman", "mean"), same_best=("same_best", "mean"),
                                     regret_rel_mean=("regret_rel", "mean")).round(4).to_string())
    # prices
    names = sorted({k for m in cal.values() for k in list(m.host) + list(m.device)})
    pd.DataFrame([dict(calibration=c, term=k, host_s=m.host.get(k, 0.0), device_s=m.device.get(k, 0.0))
                  for c, m in cal.items() for k in names if k in m.host or k in m.device]).to_csv(
        RES / "cm_terms.csv", index=False)
    # every calibration on its backend's sets
    out = []
    for name, model in cal.items():
        backend = "v100" if name.startswith("v100") else "cpu8" if name.startswith("cpu8") else None
        for s in [x for x in sources if backend and x.startswith(backend)]:
            g = df[df.set == s]
            pred = np.array([predict(model, sources[s][(r.plan, r.mode)])[0] for r in g.itertuples()])
            d = g.assign(alt=pred)
            rk2 = ranking(d, ["alt"])
            rk2 = rk2[rk2.plans >= 3]
            env = model.meta.get("environment", {})
            for mode, h in d.groupby("mode"):
                rel, dif = h.alt / h["mean"] - 1, h.alt / h.cm - 1
                r2 = rk2[rk2["mode"] == mode]
                out.append(dict(calibration=name, set=s, mode=mode, seconds=model.meta.get("calibration_seconds"),
                                grid_ok=model.meta.get("grid_steps", {}).get("ok"), node=env.get("node"),
                                date=env.get("date"), plans=len(h), median_abs_rel=rel.abs().median(),
                                bias_median=rel.median(), p90_abs_rel=rel.abs().quantile(0.9),
                                vs_a_median=dif.median(), vs_a_median_abs=dif.abs().median(),
                                vs_a_p90_abs=dif.abs().quantile(0.9), vs_a_max_abs=dif.abs().max(),
                                spearman_median=r2.spearman.median(), spearman_mean=r2.spearman.mean(),
                                same_best=r2.same_best.mean(), regret_rel_mean=r2.regret_rel.mean()))
    st = pd.DataFrame(out)
    st.to_csv(RES / "cm_calibrations.csv", index=False)
    print(st.drop(columns=["date", "grid_ok", "plans"]).round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
