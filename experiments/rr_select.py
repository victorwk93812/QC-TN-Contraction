"""Residual ranker, question 2: which generators to run, judged on the whole process against plain MinFill.

    PYTHONPATH=src .venv/bin/python experiments/rr_select.py [--threads 4] [--mode hyper]

Data: the open benchmark's reference session (`experiments/rr_data.py`): for every circuit whose MinFill plan
was timed, each generator configuration's measured planning seconds and its plan's measured contraction time.
Configurations: the seven generators at the standard limits, and FlowCutter, Tamaki and Jdrasil at 1 s and
FlowCutter at 0.1 s as further candidates (`CANDIDATES`; Tamaki and Jdrasil at 0.1 s return MinFill's plan and
are left out). Definitions as in `experiments/fp_core.py`: T_s(N) = fixed_s + N t_s, saving, overhead, N*.

Strategies (`run | pick`):

- `minfill`                                the baseline;
- `all7 | oracle, cm, flops, paper_ndcg, res_order`   all seven, 10 s limits, picked by the fastest (bound),
                                           the cost model, the flop count, the paper-kind ranker, the cost model
                                           with the order residual (both learned, circuits or families held out);
- `all7@1s | oracle, cm`                   the same with the three anytime solvers at 1 s;
- `mf+<g> | oracle, cm`                    MinFill plus one fixed configuration g;
- `fixed@N | cm`                           MinFill plus the fixed set of at most two configurations (possibly
                                           none) with the least total time for N contractions on the training
                                           circuits (folds of circuits / families held out);
- `gate@N | cm`                            MinFill, plus FlowCutter at 1 s where the MinFill plan has at least
                                           2^theta flops; theta is the threshold with the least total time for N
                                           contractions on the training circuits. No feature beyond the MinFill
                                           plan's flop count, which compiling it gives;
- `top1`, `top2 | cm`                      MinFill plus the one or two configurations the selector ranks first
                                           (`qctn.rank.select.GeneratorSelector`: trees on each configuration's
                                           measured relative saving, from features of the network and of the
                                           MinFill plan);
- `pay@N`, `pay2@N | cm`                   MinFill plus at most one / two configurations whose predicted saving
                                           over N contractions exceeds their predicted planning time;
- `oracle_one | oracle`                    MinFill plus the one configuration that gives the fastest plan (none
                                           if MinFill's is);
- `oracle_pay@N | oracle`                  MinFill plus the one configuration with the largest true net saving
                                           for N contractions, if positive.

A strategy that picks by the cost model compiles every plan it generated and prices it (measured seconds of
`compile_plan`, `program_steps` and the prediction, in `results/rr_plans.csv`); a learned selector also pays
for the network's features, the MinFill plan's description and its model calls.

Writes
- `results/rr_generators.csv`         per configuration: planning seconds, how its plan compares with MinFill's,
                                      what MinFill plus that configuration saves;
- `results/rr_select_picks.csv.gz`       per strategy and circuit;
- `results/rr_select_summary.csv`     per strategy: saving, regret, overhead, break-even, total time against
                                      MinFill for N = 1 .. 10^4, with bootstrap intervals over circuits;
- `results/rr_select_by_flops.csv`    the same by the flops of the MinFill plan;
- `results/rr_select_by_n.csv`        per N: the strategies that depend on N next to the fixed ones;
- `results/rr_select_importance.csv`  what the selector uses (gain per feature);
- `results/rr_vs_full_process.csv`    the all-seven numbers against `results/fp_*.csv` (release plans paired
                                      with our planning times).
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import rr_data  # noqa: E402

from qctn.rank import select as S  # noqa: E402
from qctn.rank.residual import RESOLUTION, folds  # noqa: E402

RES = ROOT / "results"
CANDIDATES = ("gn", "minfill_mrs", "minfillbg_mrs", "fc", "tamaki", "jdrasil", "fc@1", "tamaki@1", "jdrasil@1",
              "fc@0.1")
REPEATS = (1, 10, 100, 1000, 10000)
PRICE = ("compile_s", "steps_s", "predict_s")  # what picking by the cost model costs per candidate
SPLITS = ("cv", "lofo")
GATE = "fc@1"  # the configuration behind the flops threshold
THRESHOLDS = [float(k) for k in range(20, 44)] + [np.inf]  # log2 flops of the MinFill plan; inf: never


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(RES / name, index=False, float_format="%.6g")
    print(f"wrote results/{name}: {len(df)} rows")


# ---------------------------------------------------------------- tables

def load(mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(configs, circuits): one row per circuit and configuration, and one per circuit with the selector's
    features, for the circuits whose MinFill plan was timed."""
    c = rr_data.configs(mode)
    mf = c[c.config == "mf"].set_index("circuit")
    keep = mf.index[mf.t.notna()]
    c = c[c.circuit.isin(keep)].copy()
    # scores of question 1 (per distinct plan; learned ones are held out)
    P = pd.read_csv(RES / "rr_predictions.csv")
    P = P[P.set == f"bench_{mode}"]
    cols = [x for x in P.columns if x.split("@")[0] in ("paper_ndcg", "res_order") and x.split("@")[1] in SPLITS]
    c = c.merge(P[["circuit", "hash"] + cols], on=["circuit", "hash"], how="left")
    c["t_mf"] = c.circuit.map(mf.t)
    c["saving_rel"] = np.where(c.t.notna(), np.maximum(0.0, 1.0 - c.t / c.t_mf), 0.0)
    net = pd.read_csv(RES / "rr_networks.csv").set_index("circuit")
    gen = pd.read_csv(RES / "bench_generation.csv")
    width = gen[(gen.generator == "mf") & (gen.repeat == 0)].set_index("circuit").meta_width
    m = mf.loc[keep]
    x = net.loc[keep, S.NETWORK_FEATURES + ["network_inputs_s"]].copy()
    x["family"], x["circuit"] = m.family, keep
    x = x.assign(mf_width=width.reindex(keep), mf_log2_flops=m.log2_flops, mf_max_rank=m.max_rank,
                 mf_log2_cm=np.log2(m.cm), mf_device_wait=m.device_wait, mf_top1=m.top1, mf_extrap=m.extrap,
                 mf_sh_gemm_flops=m.sh_gemm_flops, mf_sh_call=m.sh_call, mf_planning_s=m.planning_s,
                 mf_cm=m.cm, t_mf=m.t, mf_describe_s=m.steps_s + m.predict_s)
    x["flops_bin"] = pd.cut(x.mf_log2_flops, rr_data.FLOP_BINS[0], labels=rr_data.FLOP_BINS[1]).astype(str)
    return c, x


def generators(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, h in c.groupby("config"):
        ok = h[h.t.notna()]
        ratio = ok.t / ok.t_mf
        pair = np.fmin(h.t.fillna(np.inf), h.t_mf)
        saved = float((h.t_mf - pair).sum())
        extra = float(h.planning_s.sum()) if name != "mf" else 0.0
        rows.append(dict(config=name, circuits=len(h), runnable=len(ok), fallback=int(h.fallback.fillna(False).sum()),
                         same_as_minfill=int((h.hash == h.circuit.map(c[c.config == "mf"].set_index("circuit").hash)).sum()),
                         planning_median_s=h.planning_s.median(), planning_mean_s=h.planning_s.mean(),
                         planning_p90_s=h.planning_s.quantile(0.9), planning_max_s=h.planning_s.max(),
                         planning_sum_s=h.planning_s.sum(), ratio_median=ratio.median(),
                         faster=int((ratio < 1 - RESOLUTION).sum()), slower=int((ratio > 1 + RESOLUTION).sum()),
                         pair_saving_total=saved / h.t_mf.sum(), pair_saving_s=saved,
                         pair_nstar_total=S.break_even(extra, saved)))
    order = {k: i for i, k in enumerate(S.CONFIGS)}
    return pd.DataFrame(rows).sort_values("config", key=lambda s: s.map(order)).reset_index(drop=True)


# ---------------------------------------------------------------- the selector, held out

def selector_predictions(c: pd.DataFrame, x: pd.DataFrame, features: list[str], threads: int
                         ) -> tuple[dict, dict, pd.DataFrame, float]:
    """({split: predicted relative saving}, {split: predicted planning seconds}), one column per candidate,
    each circuit predicted by a model that never saw it (cv) or its family (lofo); the gain per feature; and
    the seconds of one model call for one circuit."""
    gain = c.pivot(index="circuit", columns="config", values="saving_rel").reindex(x.index)[list(CANDIDATES)]
    plan = c.pivot(index="circuit", columns="config", values="planning_s").reindex(x.index)[list(CANDIDATES)]
    out_g, out_p = {}, {}
    for split in SPLITS:
        key = x.circuit.map(folds(x.circuit, 5, 42)).to_numpy() if split == "cv" else x.family.to_numpy()
        G, Pl = pd.DataFrame(index=x.index, columns=CANDIDATES, dtype=float), pd.DataFrame(index=x.index,
                                                                                         columns=CANDIDATES, dtype=float)
        for f in pd.unique(key):
            te = key == f
            m = S.GeneratorSelector(features, list(CANDIDATES), nthread=threads, no_plan=0.0).fit(x[~te], gain[~te], plan[~te])
            g, p = m.predict(x[te])
            G.loc[te], Pl.loc[te] = g.to_numpy(), p.to_numpy()
        out_g[split], out_p[split] = G.clip(lower=0.0), Pl
    full = S.GeneratorSelector(features, list(CANDIDATES), nthread=threads, no_plan=0.0).fit(x, gain, plan)
    imp = []
    for g, (mg, _) in full.models.items():
        score = mg.get_score(importance_type="total_gain")
        tot = sum(score.values()) or 1.0
        imp += [dict(config=g, feature=features[int(k[1:])], share=v / tot) for k, v in score.items()]
    one = x.iloc[[0]]
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        full.predict(one)
        ts.append(time.perf_counter() - t0)
    return out_g, out_p, pd.DataFrame(imp), float(np.median(ts))


# ---------------------------------------------------------------- strategies

def fixed_sets(k: int = 2) -> list[tuple[str, ...]]:
    return [()] + [s for r in range(1, k + 1) for s in itertools.combinations(CANDIDATES, r)]


def evaluate(c: pd.DataFrame, x: pd.DataFrame, sel_g: dict, sel_p: dict, call_s: float) -> pd.DataFrame:
    by_c = {name: g.set_index("config") for name, g in c.groupby("circuit", sort=False)}
    best = {name: float(g.t.min()) for name, g in by_c.items()}
    rows = []

    def add(strategy, circuit, run, pick="score", score="cm", extra=0.0, n=np.nan, split="none", cost=PRICE):
        r = S.process_row(by_c[circuit], run, pick, score, candidate_cost=cost, extra_s=extra)
        r.update(strategy=strategy, circuit=circuit, n=n, split=split, regret_s=r["t_pick"] - best[circuit])
        rows.append(r)
        return r

    # what a set costs and gives when picked by the cost model, per circuit: reused by the fixed-set search
    sets = {"+".join(s) or "none": s for s in fixed_sets()}
    over = np.zeros((len(x), len(sets)))
    tpick = np.zeros((len(x), len(sets)))
    for i, circuit in enumerate(x.index):
        for j, s in enumerate(sets.values()):
            r = S.process_row(by_c[circuit], s, "score", "cm", candidate_cost=PRICE)
            over[i, j], tpick[i, j] = r["overhead_s"], r["t_pick"]
    set_names = list(sets)
    flops = x.mf_log2_flops.to_numpy(float)

    learned_extra = x.network_inputs_s + x.mf_describe_s + 2 * call_s
    for circuit in x.index:
        add("minfill", circuit, (), "oracle")
        for pick, score, cost in (("oracle", None, PRICE), ("score", "cm", PRICE), ("score", "flops", ("compile_s",))):
            label = score or "oracle"
            add(f"all7 | {label}", circuit, S.SEVEN, pick, score, cost=cost)
            if label != "flops":
                add(f"all7@1s | {label}", circuit, S.SEVEN_1S, pick, score, cost=cost)
        for split in SPLITS:
            add(f"all7 | paper_ndcg ({split})", circuit, S.SEVEN, "score", f"paper_ndcg@{split}", split=split,
                cost=("features_s",), extra=call_s)
            add(f"all7 | res_order ({split})", circuit, S.SEVEN, "score", f"res_order@{split}", split=split,
                cost=PRICE + ("features_s",), extra=call_s)
        for g in CANDIDATES:
            add(f"mf+{g} | oracle", circuit, (g,), "oracle")
            add(f"mf+{g} | cm", circuit, (g,))
        add("mf+fc@1+jdrasil@1 | cm", circuit, ("fc@1", "jdrasil@1"))
        ok = by_c[circuit]
        ok = ok[ok.t.notna() & ok.index.isin(CANDIDATES + ("mf",))]
        b = ok.t.idxmin()
        add("oracle_one | oracle", circuit, () if b == "mf" else (b,), "oracle")
        for n in REPEATS:
            mf = by_c[circuit].loc["mf"]
            net = {g: n * (mf.t - ok.t[g]) - by_c[circuit].planning_s[g] for g in ok.index if g != "mf"}
            g = max(net, key=net.get) if net else None
            add(f"oracle_pay@{n:g} | oracle", circuit, (g,) if g and net[g] > 0 else (), "oracle", n=n)

    for split in SPLITS:
        key = x.circuit.map(folds(x.circuit, 5, 42)).to_numpy() if split == "cv" else x.family.to_numpy()
        # the best fixed set for N on the training circuits
        for n in REPEATS:
            for f in pd.unique(key):
                te = key == f
                total = (over[~te] + n * tpick[~te]).sum(axis=0)
                name = set_names[int(np.argmin(total))]
                for circuit in x.index[te]:
                    r = add(f"fixed@{n:g} ({split}) | cm", circuit, sets[name], n=n, split=split)
                    r["fixed_set"] = name
                # one number, one threshold: FlowCutter at 1 s where the MinFill plan has at least 2^theta flops
                j0, j1 = set_names.index("none"), set_names.index(GATE)
                cost0, cost1 = over[:, j0] + n * tpick[:, j0], over[:, j1] + n * tpick[:, j1]
                train = [np.where(flops[~te] >= th, cost1[~te], cost0[~te]).sum() for th in THRESHOLDS]
                theta = THRESHOLDS[int(np.argmin(train))]
                for circuit, lf in zip(x.index[te], flops[te]):
                    r = add(f"gate@{n:g} ({split}) | cm", circuit, (GATE,) if lf >= theta else (), n=n, split=split)
                    r["threshold"] = theta
        G, Pl = sel_g[split], sel_p[split]
        for k in (1, 2):
            for circuit, s in zip(x.index, S.choose_top(G, k)):
                add(f"top{k} ({split}) | cm", circuit, s, split=split, extra=learned_extra[circuit])
                add(f"top{k} ({split}) | oracle", circuit, s, "oracle", split=split, extra=learned_extra[circuit])
        for n in REPEATS:
            for k, label in ((1, "pay"), (2, "pay2")):
                for circuit, s in zip(x.index, S.choose_paying(G, Pl, x.mf_cm, n, k)):
                    add(f"{label}@{n:g} ({split}) | cm", circuit, s, n=n, split=split, extra=learned_extra[circuit])
    d = pd.DataFrame(rows)
    return d.merge(x[["family", "flops_bin", "tensors"]], left_on="circuit", right_index=True)


# ---------------------------------------------------------------- summaries

def boot(values: np.ndarray, stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    idx = np.random.default_rng(seed).integers(0, len(values), size=(n_boot, len(values)))
    s = np.array([stat(i) for i in idx])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def summarise(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = []
    for key, g in d.groupby(by + ["strategy"], sort=False):
        fixed_mf, over, tp, tm = (g[k].to_numpy(float) for k in ("fixed_mf_s", "overhead_s", "t_pick", "t_mf"))
        ns = g.nstar.to_numpy(float)
        row = dict(zip(by + ["strategy"], key))
        rel = g.regret_s / (g.t_pick - g.regret_s)
        row.update(split=g.split.iloc[0], n=g.n.iloc[0], circuits=len(g), generators_mean=g.n_run.mean(),
                   t_mf_sum=tm.sum(), t_pick_sum=tp.sum(), saving_total=1 - tp.sum() / tm.sum(),
                   saving_mean_ms=1e3 * g.saving_s.mean(), saving_median_ms=1e3 * g.saving_s.median(),
                   regret_mean_ms=1e3 * g.regret_s.mean(), regret_sum_s=g.regret_s.sum(),
                   regret_rel_mean=rel.mean(), pick_within_resolution=float((rel <= RESOLUTION).mean()),
                   slower_than_mf=float((g.saving_rel < -RESOLUTION).mean()),
                   planning_median_s=g.planning_s.median(), planning_sum_s=g.planning_s.sum(),
                   select_median_s=g.select_s.median(), overhead_median_s=np.median(over), overhead_sum_s=over.sum(),
                   nstar_median=np.median(ns), nstar_total=S.break_even(over.sum(), g.saving_s.sum()),
                   never=float(np.isinf(ns).mean()))
        for n in (10, 100, 1000):
            row[f"share_n{n}"] = float((ns <= n).mean())
        for n in REPEATS:
            ratio = lambda i, n=n: (fixed_mf[i] + over[i] + n * tp[i]).sum() / (fixed_mf[i] + n * tm[i]).sum()
            row[f"ratio_n{n}"] = ratio(np.arange(len(g)))
            if n in (10, 100, 1000) and len(g) > 20:
                row[f"ratio_n{n}_lo"], row[f"ratio_n{n}_hi"] = boot(tp, ratio)
        out.append(row)
    return pd.DataFrame(out)


REFERENCE = "mf+fc@1 | cm"


def by_n(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per N: every strategy's total time for N contractions of every circuit over MinFill's; the strategies
    that depend on N use their set for that N. `diff` is the ratio minus that of `REFERENCE` (MinFill plus
    FlowCutter at 1 s, picked by the cost model), with a paired bootstrap interval over circuits."""
    d = d.sort_values("circuit")
    groups = {k: g for k, g in d.groupby("strategy", sort=False)}
    ref = groups[REFERENCE]
    idx = np.random.default_rng(seed).integers(0, len(ref), size=(n_boot, len(ref)))
    rows = []
    for n in REPEATS:
        def parts(g):
            fm, ov, tp, tm = (g[k].to_numpy(float) for k in ("fixed_mf_s", "overhead_s", "t_pick", "t_mf"))
            return fm + ov + n * tp, fm + n * tm

        rnum, rden = parts(ref)
        rboot = rnum[idx].sum(axis=1) / rden[idx].sum(axis=1)
        for name, g in groups.items():
            gn = g.n.iloc[0]
            if not (np.isnan(gn) or gn == n) or len(g) != len(ref):
                continue
            num, den = parts(g)
            b = num[idx].sum(axis=1) / den[idx].sum(axis=1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            dlo, dhi = np.percentile(b - rboot, [2.5, 97.5])
            rows.append(dict(n=n, strategy=name.replace(f"@{n:g} ", "@N ") if not np.isnan(gn) else name,
                             split=g.split.iloc[0], ratio=num.sum() / den.sum(), lo=lo, hi=hi,
                             diff=num.sum() / den.sum() - rnum.sum() / rden.sum(), diff_lo=dlo, diff_hi=dhi,
                             generators_mean=g.n_run.mean(), saving_total=1 - g.t_pick.sum() / g.t_mf.sum(),
                             overhead_sum_s=g.overhead_s.sum(), planning_median_s=g.planning_s.median(),
                             ahead_of_minfill=float((num < den).mean())))
    return pd.DataFrame(rows).sort_values(["n", "ratio"]).reset_index(drop=True)


def versus_full_process(summary: pd.DataFrame) -> pd.DataFrame:
    """The all-seven strategies here (our plans, compute-node planning times, 229 circuits) next to the
    full-process analysis (release plans, login-node planning times, 224 circuits)."""
    fs = pd.read_csv(RES / "fp_summary.csv")
    fs = fs[(fs["mode"] == "hyper") & (fs.group_by == "all")].set_index(["limit_s", "strategy"])
    fb = pd.read_csv(RES / "fp_breakeven.csv")
    fb = fb[(fb["mode"] == "hyper") & (fb.run == "seq")].set_index(["limit_s", "strategy"])
    s = summary.set_index("strategy")
    pairs = [("minfill", "minfill", 10), ("all7 | oracle", "oracle", 10), ("all7 | flops", "flops", 10),
             ("all7 | paper_ndcg (cv)", "ranker_ours_ndcg", 10), ("all7 | cm", None, 10),
             ("all7 | res_order (cv)", None, 10), ("all7@1s | oracle", "oracle", 1),
             ("mf+gn | oracle", "pair_gn_oracle", 10), ("mf+minfill_mrs | oracle", "pair_minfill_mrs_oracle", 10),
             ("mf+minfillbg_mrs | oracle", "pair_minfillbg_mrs_oracle", 10), ("mf+jdrasil | oracle", None, 10),
             ("mf+jdrasil@1 | oracle", None, 1), ("mf+fc@1 | oracle", None, 1)]
    rows = []
    for new, old, limit in pairs:
        r = s.loc[new]
        row = dict(strategy=new, fp_strategy=old or "", fp_limit_s=limit, circuits=r.circuits, t_mf_sum=r.t_mf_sum,
                   saving_total=r.saving_total, saving_mean_ms=r.saving_mean_ms, saving_median_ms=r.saving_median_ms,
                   regret_mean_ms=r.regret_mean_ms, overhead_median_s=r.overhead_median_s, nstar_median=r.nstar_median,
                   nstar_total=r.nstar_total, never=r.never, ratio_n100=r.ratio_n100, ratio_n1000=r.ratio_n1000)
        if old and (limit, old) in fb.index:
            b = fb.loc[(limit, old)]
            row.update(fp_circuits=b.circuits, fp_overhead_median_s=b.overhead_median_s, fp_nstar_median=b.nstar_median,
                       fp_nstar_total=b.nstar_total, fp_never=b.never, fp_ratio_n100=b.time_ratio_n100,
                       fp_ratio_n1000=b.time_ratio_n1000)
            if (limit, old) in fs.index:
                o = fs.loc[(limit, old)]
                row.update(fp_t_mf_sum=o.t_mf_sum, fp_saving_total=o.saving_total_rel,
                           fp_saving_mean_ms=1e3 * o.saving_mean_s, fp_saving_median_ms=1e3 * o.saving_median_s,
                           fp_regret_mean_ms=1e3 * o.regret_mean_s)
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mode", default="hyper")
    a = ap.parse_args(argv)
    if a.threads > 8:
        raise SystemExit("at most 8 threads")
    c, x = load(a.mode)
    write(generators(c), "rr_generators.csv")
    features = S.NETWORK_FEATURES + S.MINFILL_FEATURES
    sel_g, sel_p, imp, call_s = selector_predictions(c, x, features, a.threads)
    print(f"{len(x)} circuits; one selector call for one circuit: {1e3 * call_s:.1f} ms")
    write(imp.sort_values(["config", "share"], ascending=[True, False]), "rr_select_importance.csv")
    d = evaluate(c, x, sel_g, sel_p, call_s)
    # ablation: the selector without the MinFill plan's features (network only)
    g0, p0, _, _ = selector_predictions(c, x, S.NETWORK_FEATURES, a.threads)
    by_c = {name: g.set_index("config") for name, g in c.groupby("circuit", sort=False)}
    extra = []
    for split in SPLITS:
        for circuit, s in zip(x.index, S.choose_top(g0[split], 1)):
            r = S.process_row(by_c[circuit], s, "score", "cm", candidate_cost=PRICE,
                              extra_s=float(x.network_inputs_s[circuit]) + 2 * call_s)
            r.update(strategy=f"top1 network only ({split}) | cm", circuit=circuit, n=np.nan, split=split,
                     regret_s=r["t_pick"] - float(by_c[circuit].t.min()))
            extra.append(r)
    d = pd.concat([d, pd.DataFrame(extra).merge(x[["family", "flops_bin", "tensors"]], left_on="circuit",
                                                right_index=True)], ignore_index=True)
    write(d, "rr_select_picks.csv.gz")
    s = summarise(d, [])
    write(s, "rr_select_summary.csv")
    main_strategies = ["minfill", "all7 | oracle", "all7 | cm", "all7@1s | cm", "mf+fc@1 | cm", "mf+fc@0.1 | cm",
                       "mf+jdrasil | cm", "mf+jdrasil@1 | cm", "top1 (cv) | cm", "top1 (lofo) | cm",
                       "top2 (cv) | cm", "oracle_one | oracle"]
    order = {k: i for i, k in enumerate(rr_data.FLOP_BINS[1])}
    bf = summarise(d[d.strategy.isin(main_strategies) | d.strategy.str.startswith(("pay@", "fixed@", "gate@", "oracle_pay@"))],
                   ["flops_bin"])
    write(bf.sort_values("flops_bin", key=lambda k: k.map(order), kind="stable"), "rr_select_by_flops.csv")
    bn = by_n(d)
    write(bn, "rr_select_by_n.csv")
    fx = d[d.strategy.str.startswith("fixed@")]
    print(fx.groupby(["strategy", "fixed_set"]).size().to_string())
    print(d[d.strategy.str.startswith("gate@")].groupby(["strategy", "threshold"]).size().to_string())
    write(versus_full_process(s), "rr_vs_full_process.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    show = ["strategy", "generators_mean", "saving_total", "regret_mean_ms", "pick_within_resolution",
            "planning_median_s", "overhead_sum_s", "nstar_median", "nstar_total", "ratio_n1", "ratio_n10",
            "ratio_n100", "ratio_n1000", "ratio_n10000"]
    print(s[show].round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
