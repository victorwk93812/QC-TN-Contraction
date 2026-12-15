"""Benchmark, step 3: tables from the dataset: plans and times, noise, limits, repeats, the release's plans.

    PYTHONPATH=src .venv/bin/python experiments/bench_analyze.py [--dataset results/bench_v1]

Reads the dataset (`qctn.bench.Dataset`), `results/bench_circuits.csv`, `results/p4full_timing.csv` and the
release's plan files. Session `s1` is the reference for every plan time; `s2` is only used for the noise across
sessions. The statistic is the mean of the 50 runs. Writes

- `results/bench_table.csv`: one row per plan record (repeat 0) and mode: circuit, family, tensors, generator,
  time limit, planning seconds, fallback, hash, `same_as` (first record with that plan), compiled flops, and the
  plan's timing in s1 (n, mean, median, min, std, status), the MinFill plan's time in the same block
  (`mf_mean`: mean of its three timings) and `speedup` = mf_mean / mean. These are the columns the full-process
  analysis needs.
- `results/bench_timings.csv`: one row per timing record with the statistics of its repeats (no raw times).
- `results/bench_noise.csv`: relative differences between timings that should agree, by level (`repeats`: the
  standard error of a mean; `controls`: the MinFill plan's three timings in a block, pairwise; `identical`: a
  plan timed again under another generator's name against its first timing in the block; `sessions`: a plan's
  mean in s2 against s1; `sessions_speedup`: the same for its time relative to the block's MinFill time), mode
  and time scale; `bench_noise_pairs.csv` has the pairs.
- `results/bench_resolved.csv`: per circuit, which differences between its plans exceed the noise within a
  block (the 95th percentile of the `controls` and `identical` differences at that time scale).
- `results/bench_limits_summary.csv`: the three anytime solvers at each limit: fallbacks, plans identical to the
  10 s plan, contraction time and flops against the 10 s plan, planning seconds; `bench_limits_best.csv`: the
  best of the seven plans per circuit when the anytime solvers get each limit, against MinFill.
- `results/bench_repeats.csv` and `bench_repeats_summary.csv`: the three runs of each anytime solver on the
  sampled circuits: distinct plans, range of flops and width.
- `results/bench_vs_release.csv` and `bench_vs_release_summary.csv`: our plan against the release's plan of the
  same generator on the same network: identical or not, our time against the full run's time of the
  release's plan (`ratio`), and the same with each time divided by its own run's MinFill time (`rel_ratio`),
  which removes what the two runs' sessions differ by. `rqc_hyper` marks RQC rows in hyperindex mode, where
  the full run's networks had other (unrecorded) gate draws.
- `results/bench_planning.csv`: planning seconds per generator and limit, next to phase 3's (login node).
- `results/bench_planning_load.csv` (only if `--loaded` exists): the generator runs of four shards that first
  ran on a node under heavy load from other jobs, against their reruns in the dataset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_generate import ANYTIME, DATASET, RESULTS, flat  # noqa: E402

GENS = ("mf", "gn", "minfill_mrs", "minfillbg_mrs", "fc", "tamaki", "jdrasil")
SCALES = (("all", 0.0, np.inf), ("<10 ms", 0.0, 0.01), ("10-100 ms", 0.01, 0.1), (">=100 ms", 0.1, np.inf))


def tag(session: str) -> str:
    return session.split("-")[0]


def timing_frame(ds) -> pd.DataFrame:
    from qctn.bench import stats

    rows = []
    for t in ds.timings:
        s = stats(t["times"])
        rows.append(dict(session=t["session"], tag=tag(t["session"]), node=t["node"], gpu_index=t["gpu_index"],
                         position=t["position"], block_position=t.get("block_position"), circuit=t["circuit"],
                         mode=t["mode"], plan=t["plan"], plan_id=t["plan_id"], role=t["role"],
                         control=t.get("control"), status=t["status"], **s,
                         cv=s["std"] / s["mean"] if s["n"] > 1 else np.nan,
                         warmup_s=(t.get("warmup_times") or [np.nan])[0],
                         result_re=(t.get("result") or [np.nan, np.nan])[0],
                         result_im=(t.get("result") or [np.nan, np.nan])[1], **(t.get("program") or {})))
    return pd.DataFrame(rows)


def rel(a, b):
    """Relative difference of two positive numbers, against their mean."""
    return (b - a) / ((a + b) / 2)


def quantiles(x: pd.Series) -> dict:
    a = x.abs()
    return dict(pairs=len(x), median_abs=a.median(), p90_abs=a.quantile(0.9), p95_abs=a.quantile(0.95), max_abs=a.max(),
                median_signed=x.median())


# ---------------------------------------------------------------- table

def table(ds, T: pd.DataFrame, circ: pd.DataFrame) -> pd.DataFrame:
    s1 = sorted({s for s in T.session if tag(s) == "s1"})
    t = ds.table(sessions=s1)
    t = t[t.repeat == 0].drop(columns=["repeat"])
    cost = pd.DataFrame([dict(plan_id=p["id"], **{f"{m}_log2_flops": (c or {}).get("log2_flops")
                                                 for m, c in (p.get("cost") or {}).items()}) for p in ds.plans])
    t = t.merge(cost, on="plan_id", how="left")
    t["log2_flops"] = np.where(t["mode"] == "hyper", t.get("hyper_log2_flops"), t.get("dense_log2_flops"))
    t = t.drop(columns=[c for c in ("hyper_log2_flops", "dense_log2_flops") if c in t])
    mf = (T[(T.tag == "s1") & T.control.notna() & (T.status == "ok")].groupby(["circuit", "mode"])["mean"].mean()
          .rename("mf_mean").reset_index())
    t = t.merge(mf, on=["circuit", "mode"], how="left")
    t["speedup"] = t.mf_mean / t["mean"]
    t = t.merge(circ[["circuit", "family", "tensors", "sample"]], on="circuit", how="left")
    # dense rows only where the circuit has a dense block
    dense = set(T[(T.tag == "s1") & (T["mode"] == "dense")].circuit)
    t = t[(t["mode"] == "hyper") | t.circuit.isin(dense)]
    first = ["circuit", "family", "tensors", "sample", "generator", "time_limit", "mode", "planning_s", "status",
             "fallback", "n_steps", "log2_flops", "timing_status", "n", "mean", "median", "min", "std", "mf_mean",
             "speedup", "hash", "same_as", "plan_id", "timed_as", "session", "node", "network", "seed", "host"]
    return t[[c for c in first if c in t]].sort_values(["circuit", "mode", "time_limit", "generator"],
                                                       na_position="first")


# ---------------------------------------------------------------- noise

def noise(T: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok = T[T.status == "ok"]
    pairs = []
    # repeats: standard error of the mean of a timing, relative
    for r in ok.itertuples():
        pairs.append(dict(level="repeats", mode=r.mode, circuit=r.circuit, session=r.session, plan=r.plan,
                          scale_s=r.mean, d=r.cv / np.sqrt(r.n), what="se/mean"))
    # controls: the MinFill plan's three timings of a block
    for (s, c, m), g in ok[ok.control.notna()].groupby(["session", "circuit", "mode"]):
        v = g.set_index("control")["mean"]
        for a, b in (("start", "mid"), ("mid", "end"), ("start", "end")):
            if a in v and b in v:
                pairs.append(dict(level="controls", mode=m, circuit=c, session=s, plan=g.plan.iloc[0],
                                  scale_s=(v[a] + v[b]) / 2, d=rel(v[a], v[b]), what=f"{a}-{b}"))
    # identical plans under another name, against the first timing of that plan in the block
    first = ok[ok.role == "plan"].set_index(["session", "circuit", "mode", "plan"])["mean"]
    for r in ok[ok.role == "duplicate"].itertuples():
        k = (r.session, r.circuit, r.mode, r.plan)
        if k in first.index:
            pairs.append(dict(level="identical", mode=r.mode, circuit=r.circuit, session=r.session, plan=r.plan,
                              scale_s=(first[k] + r.mean) / 2, d=rel(first[k], r.mean), what=r.plan_id))
    # sessions: the same plan in s1 and s2, raw and relative to the block's MinFill time
    mfm = ok[ok.control.notna()].groupby(["tag", "circuit", "mode"])["mean"].mean()
    p = ok[ok.role == "plan"].set_index(["tag", "circuit", "mode", "plan"])["mean"]
    if "s2" in p.index.get_level_values(0):
        for (c, m, h), t2 in p["s2"].items():
            if ("s1", c, m, h) not in p.index:
                continue
            t1 = p[("s1", c, m, h)]
            pairs.append(dict(level="sessions", mode=m, circuit=c, session="s1|s2", plan=h, scale_s=(t1 + t2) / 2,
                              d=rel(t1, t2), what="s2 vs s1"))
            if ("s1", c, m) in mfm.index and ("s2", c, m) in mfm.index:
                pairs.append(dict(level="sessions_speedup", mode=m, circuit=c, session="s1|s2", plan=h,
                                  scale_s=(t1 + t2) / 2, d=rel(t1 / mfm[("s1", c, m)], t2 / mfm[("s2", c, m)]),
                                  what="s2 vs s1, t / t_mf"))
    P = pd.DataFrame(pairs)
    rows = []
    for (lev, m), g in P.groupby(["level", "mode"], sort=False):
        for name, lo, hi in SCALES:
            x = g[(g.scale_s >= lo) & (g.scale_s < hi)].d
            if len(x):
                rows.append(dict(level=lev, mode=m, scale=name, circuits=g[(g.scale_s >= lo) & (g.scale_s < hi)]
                                 .circuit.nunique(), **quantiles(x)))
    return pd.DataFrame(rows), P


# ---------------------------------------------------------------- limits

def limits(tab: pd.DataFrame, gen: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = tab[tab["mode"] == "hyper"]
    meta = gen[gen.repeat == 0].set_index("id")
    rows = []
    for g in ANYTIME:
        d = h[h.generator == g]
        ref = d[d.time_limit == 10.0].set_index("circuit")
        for lim in sorted(d.time_limit.dropna().unique(), reverse=True):
            x = d[d.time_limit == lim].set_index("circuit")
            j = x.join(ref.add_suffix("_10"), how="inner")
            m = meta.loc[x.plan_id]
            both = j[(j.timing_status == "ok") & (j.timing_status_10 == "ok")]
            r = both["mean"] / both.mean_10
            diff = both[both.hash != both.hash_10]
            rd = diff["mean"] / diff.mean_10
            rows.append(dict(
                generator=g, time_limit=lim, circuits=len(x), no_plan_fallback=int(x.fallback.fillna(False).sum()),
                stopped=int(m.meta_stopped.fillna(False).sum()) if "meta_stopped" in m else np.nan,
                planning_s_median=x.planning_s.median(), planning_s_p90=x.planning_s.quantile(0.9),
                planning_s_max=x.planning_s.max(), solver_s_median=m.meta_solver_elapsed.median(),
                same_plan_as_10s=int((j.hash == j.hash_10).sum()), timed_both=len(both),
                time_ratio_median=r.median(), time_ratio_p10=r.quantile(0.1), time_ratio_p90=r.quantile(0.9),
                time_ratio_max=r.max(), total_time_ratio=both["mean"].sum() / both.mean_10.sum(),
                differing_plans=len(diff), differing_ratio_median=rd.median(),
                differing_slower_5pct=int((rd > 1.05).sum()), differing_faster_5pct=int((rd < 1 / 1.05).sum()),
                d_log2_flops_median=(both.log2_flops - both.log2_flops_10).median(),
                d_log2_flops_max=(both.log2_flops - both.log2_flops_10).max()))
    # best of seven when the anytime solvers get each limit; the other four are the same in every scenario
    fixed = h[~h.generator.isin(ANYTIME) & (h.timing_status == "ok")]
    best = []
    for lim in sorted(h.time_limit.dropna().unique(), reverse=True):
        cand = pd.concat([fixed, h[h.generator.isin(ANYTIME) & (h.time_limit == lim) & (h.timing_status == "ok")]])
        allp = pd.concat([h[~h.generator.isin(ANYTIME)], h[h.generator.isin(ANYTIME) & (h.time_limit == lim)]])
        plan_s = allp.groupby("circuit").planning_s.sum()
        b = cand.loc[cand.groupby("circuit")["mean"].idxmin()].set_index("circuit")
        mf = fixed[fixed.generator == "mf"].set_index("circuit")["mean"]
        j = b.join(mf.rename("t_mf"), how="inner")
        j["planning_all_s"] = plan_s.reindex(j.index)
        j["planning_mf_s"] = fixed[fixed.generator == "mf"].set_index("circuit").planning_s.reindex(j.index)
        save = (j.t_mf - j["mean"]).sum()
        over = (j.planning_all_s - j.planning_mf_s).sum()
        best.append(dict(anytime_limit=lim, circuits=len(j), sum_t_mf=j.t_mf.sum(), sum_t_best=j["mean"].sum(),
                         saving_pct=100 * (1 - j["mean"].sum() / j.t_mf.sum()),
                         best_is_mf=int((j.hash == fixed[fixed.generator == "mf"].set_index("circuit").hash
                                         .reindex(j.index)).sum()),
                         planning_all_s_median=j.planning_all_s.median(), planning_all_s_sum=j.planning_all_s.sum(),
                         break_even_repeats=over / save if save > 0 else np.inf,
                         **{f"best_{g}": int((j.generator == g).sum()) for g in GENS}))
    return pd.DataFrame(rows), pd.DataFrame(best)


# ---------------------------------------------------------------- repeated runs

def repeats(gen: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = gen[gen.generator.isin(ANYTIME) & (gen.status == "ok")]
    n = g.groupby(["circuit", "generator", "time_limit"]).repeat.transform("nunique")
    g = g[n > 1]
    if g.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    for (c, s, lim), d in g.groupby(["circuit", "generator", "time_limit"]):
        f, w = d.hyper_log2_flops.astype(float), d.hyper_max_rank.astype(float)
        rows.append(dict(circuit=c, generator=s, time_limit=lim, runs=len(d), distinct_plans=d.hash.nunique(),
                         fallbacks=int(d.fallback.sum()), log2_flops_min=f.min(), log2_flops_range=f.max() - f.min(),
                         max_rank_min=w.min(), max_rank_range=w.max() - w.min(),
                         planning_s_range=d.planning_s.max() - d.planning_s.min()))
    R = pd.DataFrame(rows)
    S = R.groupby(["generator", "time_limit"]).agg(
        circuits=("circuit", "size"), all_runs_identical=("distinct_plans", lambda x: int((x == 1).sum())),
        three_distinct=("distinct_plans", lambda x: int((x == 3).sum())),
        mixed_fallback=("fallbacks", lambda x: int(((x > 0) & (x < 3)).sum())),
        log2_flops_range_median=("log2_flops_range", "median"),
        log2_flops_range_p90=("log2_flops_range", lambda x: x.quantile(0.9)),
        log2_flops_range_max=("log2_flops_range", "max"), max_rank_range_max=("max_rank_range", "max")).reset_index()
    return R, S.sort_values(["generator", "time_limit"], ascending=[True, False])


# ---------------------------------------------------------------- the release's plans

def release(ds, tab: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from qctn.bench import plan_hash, to_ssa
    from qctn.paths import authors_plans
    from qctn.plans.authors import read_plan

    full = pd.read_csv(RESULTS / "p4full_timing.csv")
    full = full[full.generator.isin(GENS)]
    nets = {n["source"]: n for n in ds.networks}
    ours = tab[(tab.time_limit.isna()) | (tab.time_limit == 10.0)].set_index(["circuit", "generator", "mode"])
    hashes: dict[str, str | None] = {}
    rows = []
    for r in full.itertuples():
        net = nets.get(r.source)
        if net is None or (net["circuit"], r.generator, r.mode) not in ours.index:
            continue
        if r.plan not in hashes:
            try:
                plan = read_plan(authors_plans() / f"resultats_{r.plan}.txt")
                ssa = to_ssa([f"t{i + 1}" for i in range(net["tensors"])], [(s.a, s.b, s.c) for s in plan.steps])
                hashes[r.plan] = plan_hash(net["hash"], ssa)
            except Exception:  # noqa: BLE001 - unreadable or partial plan
                hashes[r.plan] = None
        o = ours.loc[(net["circuit"], r.generator, r.mode)]
        rows.append(dict(circuit=net["circuit"], release_plan=r.plan, generator=r.generator, mode=r.mode,
                         family=o.family, tensors=o.tensors, rqc_hyper=(o.family == "RQC" and r.mode == "hyper"),
                         identical=hashes[r.plan] is not None and hashes[r.plan] == o.hash,
                         ours_fallback=o.fallback, ours_status=o.timing_status, release_status=r.status,
                         ours_mean=o["mean"], release_mean=r.mean if r.status == "ok" else np.nan,
                         ours_speedup=o.speedup, release_speedup=r.sp_mean if r.status == "ok" else np.nan,
                         ours_log2_flops=o.log2_flops, release_log2_flops=r.log2_flops,
                         ours_hash=o.hash, release_hash=hashes[r.plan]))
    R = pd.DataFrame(rows)
    # ratio: our time over the full run's time of the release's plan. rel_ratio: the same with each time
    # divided by its own run's MinFill time, which removes what the two runs' sessions differ by.
    R["ratio"] = R.ours_mean / R.release_mean
    R["rel_ratio"] = R.release_speedup / R.ours_speedup
    out = []
    for (m, rq, g, same), d in R.groupby(["mode", "rqc_hyper", "generator", "identical"]):
        x, y = d.ratio.dropna(), d.rel_ratio.dropna()
        both = d.dropna(subset=["ratio"])
        out.append(dict(mode=m, rqc_hyper=rq, generator=g, identical=same, plans=len(d), timed_both=len(x),
                        ratio_median=x.median(), ratio_p10=x.quantile(0.1), ratio_p90=x.quantile(0.9),
                        abs_dev_median=(x - 1).abs().median(), abs_dev_p95=(x - 1).abs().quantile(0.95),
                        total_ratio=both.ours_mean.sum() / both.release_mean.sum() if len(x) else np.nan,
                        rel_pairs=len(y), rel_ratio_median=y.median(), rel_ratio_p10=y.quantile(0.1),
                        rel_ratio_p90=y.quantile(0.9), rel_abs_dev_median=(y - 1).abs().median(),
                        rel_abs_dev_p95=(y - 1).abs().quantile(0.95),
                        ours_faster_5pct=int((y < 1 / 1.05).sum()), ours_slower_5pct=int((y > 1.05).sum()),
                        d_log2_flops_median=(d.ours_log2_flops - d.release_log2_flops).median()))
    return R, pd.DataFrame(out)


# ---------------------------------------------------------------- planning times

def planning(gen: pd.DataFrame) -> pd.DataFrame:
    g = gen[(gen.repeat == 0)]
    p3 = pd.read_csv(RESULTS / "p3_generators_all.csv")
    p3 = p3[p3.choice == "canonical"].groupby("generator").ours_elapsed_s.median()
    rows = []
    for (s, lim), d in g.groupby(["generator", "time_limit"], dropna=False):
        ok = d[d.status == "ok"]
        rows.append(dict(generator=s, time_limit=lim, runs=len(d), plans=len(ok), skipped=len(d) - len(ok),
                         fallback=int(ok.fallback.sum()), median_s=ok.planning_s.median(), mean_s=ok.planning_s.mean(),
                         p90_s=ok.planning_s.quantile(0.9), max_s=ok.planning_s.max(), sum_s=ok.planning_s.sum(),
                         p3_login_median_s=p3.get(s) if (pd.isna(lim) or lim == 10.0) else np.nan,
                         hosts="; ".join(sorted(set(d.host)))))
    out = pd.DataFrame(rows)
    out["order"] = out.generator.map(GENS.index)
    return out.sort_values(["time_limit", "order"], ascending=[False, True], na_position="first").drop(columns="order")


def resolved(tab: pd.DataFrame, P: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which differences between a circuit's plans exceed the noise within a block (hyperindex mode, s1).

    The threshold is the 95th percentile of the relative difference between two timings of the same plan in one
    block (levels `controls` and `identical` pooled, per time scale of `SCALES`). Per circuit: the distinct
    timed plans, the spread max / min, whether the fastest plan is resolved from MinFill's and from the second
    fastest, and how many of the plan pairs are resolved."""
    pool = P[P.level.isin(["controls", "identical"]) & (P["mode"] == "hyper")]
    thr = {name: pool[(pool.scale_s >= lo) & (pool.scale_s < hi)].d.abs().quantile(0.95) for name, lo, hi in SCALES}

    def threshold(t):
        name = next(n for n, lo, hi in SCALES[1:] if lo <= t < hi)
        return thr[name] if np.isfinite(thr[name]) else thr["all"]

    h = tab[(tab["mode"] == "hyper") & (tab.timing_status == "ok")].drop_duplicates(["circuit", "hash"])
    rows = []
    for c, d in h.groupby("circuit"):
        t = np.sort(d["mean"].to_numpy())
        mf = d[d.generator == "mf"]["mean"]
        th = threshold(t[0])
        pairs = [(a, b) for i, a in enumerate(t) for b in t[i + 1:]]
        rows.append(dict(circuit=c, family=d.family.iloc[0], tensors=d.tensors.iloc[0], plans=len(t), best_s=t[0],
                         threshold=th, spread=t[-1] / t[0],
                         mf_over_best=mf.iloc[0] / t[0] if len(mf) else np.nan,
                         best_beats_mf=bool(len(mf) and rel(t[0], mf.iloc[0]) > th),
                         best_beats_second=bool(len(t) > 1 and rel(t[0], t[1]) > th),
                         pairs=len(pairs), pairs_resolved=sum(rel(a, b) > th for a, b in pairs)))
    R = pd.DataFrame(rows)
    S = pd.DataFrame([dict(
        circuits=len(R), plans=int(R.plans.sum()), spread_median=R.spread.median(), spread_p90=R.spread.quantile(0.9),
        best_beats_mf=int(R.best_beats_mf.sum()), best_beats_second=int(R.best_beats_second.sum()),
        pairs=int(R.pairs.sum()), pairs_resolved=int(R.pairs_resolved.sum()),
        **{f"threshold {k}": v for k, v in thr.items()})])
    return R, S


def loaded(gen: pd.DataFrame, raw: Path) -> pd.DataFrame:
    """The same generator runs on a node under heavy load from other jobs (`raw`: the set-aside output of
    `bench_generate.py run`), against the dataset's runs of the same circuits: planning seconds and plans."""
    from qctn.bench import read_jsonl

    rows = [flat(r) for f in sorted(raw.glob("plans/*.jsonl")) for r in read_jsonl(f) if r["record"] == "plan"]
    if not rows:
        return pd.DataFrame()
    j = pd.DataFrame(rows).merge(gen, on="id", suffixes=("_loaded", ""))
    j = j[(j.status == "ok") & (j.status_loaded == "ok")]
    out = []
    for (g, lim), d in j.groupby(["generator", "time_limit"], dropna=False):
        r = d.planning_s_loaded / d.planning_s
        df = d.hyper_log2_flops_loaded.astype(float) - d.hyper_log2_flops.astype(float)
        out.append(dict(generator=g, time_limit=lim, runs=len(d), circuits=d.circuit.nunique(),
                        load1_loaded=d.meta_load1_loaded.median(), load1=d.meta_load1.median(),
                        planning_ratio_median=r.median(), planning_ratio_p90=r.quantile(0.9),
                        planning_ratio_max=r.max(),
                        same_plan=int((d.hash == d.hash_loaded).sum()),
                        fallback_loaded=int(d.fallback_loaded.sum()), fallback=int(d.fallback.sum()),
                        d_log2_flops_median=df.median(), d_log2_flops_p90=df.quantile(0.9), d_log2_flops_max=df.max(),
                        worse_plans=int((df > 1e-9).sum()), better_plans=int((df < -1e-9).sum())))
    out = pd.DataFrame(out)
    out["order"] = out.generator.map(GENS.index)
    return out.sort_values(["time_limit", "order"], ascending=[False, True], na_position="first").drop(columns="order")


def main(argv=None):
    from qctn.bench import Dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--loaded", default=str(RESULTS / "raw" / "bench" / "gen1_loaded"),
                    help="raw output of generator runs on a loaded node, if any")
    a = ap.parse_args(argv)
    out = Path(a.out)
    ds = Dataset.load(a.dataset)
    problems = ds.validate()
    if problems:
        sys.exit("invalid dataset:\n" + "\n".join(problems[:20]))
    circ = pd.read_csv(RESULTS / "bench_circuits.csv")
    gen = pd.DataFrame([flat(p) for p in ds.plans])
    T = timing_frame(ds)
    T.to_csv(out / "bench_timings.csv", index=False)
    tab = table(ds, T, circ)
    tab.to_csv(out / "bench_table.csv", index=False)
    N, P = noise(T)
    N.to_csv(out / "bench_noise.csv", index=False)
    P.to_csv(out / "bench_noise_pairs.csv", index=False)
    RV, RVS = resolved(tab, P)
    RV.to_csv(out / "bench_resolved.csv", index=False)
    L, B = limits(tab, gen)
    L.to_csv(out / "bench_limits_summary.csv", index=False)
    B.to_csv(out / "bench_limits_best.csv", index=False)
    R, RS = repeats(gen)
    R.to_csv(out / "bench_repeats.csv", index=False)
    RS.to_csv(out / "bench_repeats_summary.csv", index=False)
    V, VS = release(ds, tab)
    V.to_csv(out / "bench_vs_release.csv", index=False)
    VS.to_csv(out / "bench_vs_release_summary.csv", index=False)
    PL = planning(gen)
    PL.to_csv(out / "bench_planning.csv", index=False)
    LD = loaded(gen, Path(a.loaded)) if Path(a.loaded).is_dir() else pd.DataFrame()
    if len(LD):
        LD.to_csv(out / "bench_planning_load.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4g}".format)
    for name, df in (("noise", N), ("resolved differences", RVS), ("limits", L), ("best of seven", B),
                     ("repeated runs", RS),
                     ("against the release's plans", VS), ("planning", PL.drop(columns="hosts")),
                     ("planning on a loaded node", LD)):
        print(f"\n== {name}\n{df.to_string(index=False)}")
    h = tab[tab["mode"] == "hyper"]
    print(f"\n{len(ds.networks)} networks, {len(ds.plans)} plan records, {len(ds.steps)} distinct plans, "
          f"{len(ds.timings)} timings; hyper rows timed ok: {(h.timing_status == 'ok').sum()} of {len(h)}")
    print(T.assign(status=T.status.str.split(":").str[0]).groupby(["tag", "mode", "role"]).status.value_counts()
          .to_string())


if __name__ == "__main__":
    sys.exit(main())
