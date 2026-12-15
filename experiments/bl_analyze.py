"""Larger circuits, stage 1: the tables behind the size list.

    PYTHONPATH=src .venv/bin/python experiments/bl_analyze.py

Reads `results/bl_sweep.csv` (MinFill plans of every swept instance), `results/bl_planning.csv` (the seven
generators on the candidate networks), `results/bl_probes.csv` (GPU probes) and the open benchmark's tables, and
writes

- `results/bl_families.csv`: per catalog family, whether it can grow, how far its MinFill plan fits the card, and
  how many instances have a MinFill plan of a second or more;
- `results/bl_generators.csv`: per generator and limit on the candidate networks: planning seconds, plans that
  fit, fallbacks; `results/bl_frontier.csv`: the networks whose MinFill plan doesn't fit, with the generators
  whose plan does;
- `results/bl_series.csv`: per generated series (each RQC grid, QFT, QFT_IQFT, GHZ), how far MinFill's plan fits;
- `results/bl_gn.csv`: Girvan-Newman's seconds against the network's size; `results/bl_gn_limits.csv`: what a
  time limit on it costs in planning seconds and in the predicted best plan;
- `results/bl_size_list.csv`: the list (one row per network): size, MinFill plan, generators that fit, planning
  seconds, predicted best plan, GPU seconds to time it under the long-run rule;
- `results/bl_options.csv`: the options for the run, with their GPU-hours;
- `results/bl_slicing.csv`: per family, the instances whose MinFill plan needs more memory than the card has,
  by how much, and what they would take if slicing cost nothing.

Predicted seconds are from the cost model with calibration `v100_a`, corrected by `--bias` (measured /
predicted on the probes) where a table says "corrected".
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402
import bl_sizes as S  # noqa: E402

R = B.RESULTS
GENERATED = {"GHZ": "QXTools create_ghz_circuit(n)", "QFT": "QXTools create_qft_circuit(n)",
             "QFT_IQFT": "QXZoo QFT + inverse QFT (n)", "RQC": "QXZoo create_RQC(rows, cols, depth)"}
SEVEN = ("mf", "gn", "minfill_mrs", "minfillbg_mrs", "fc", "tamaki", "jdrasil")
OVERHEAD_S = 15.0  # per timed plan: leaves to the GPU, compile, pool


def families(sw: pd.DataFrame, limit: float) -> pd.DataFrame:
    rows = []
    cat = sw[sw.catalog_family & (sw.fit != "error")]
    for fam, d in cat.groupby("family"):
        fits = d[d.fit == "fits"]
        over = d[d.fit != "fits"]
        top = fits.sort_values("pred_a_s").tail(1)
        dev = fits[fits.device_s > fits.host_s]  # more device time than host time: arithmetic-bound
        new = d[~d.in_bench]
        if fam in GENERATED:
            grow = f"generated: {GENERATED[fam]}"
        else:
            grow = (f"release files only: {len(new)} not in the benchmark ({', '.join(new.circuit.head(6))}"
                    f"{', ...' if len(new) > 6 else ''})" if len(new) else "no: every release file is in the benchmark")
        size = d.circuit.str.extract(r"(\d+)$")[0].astype(float)
        first_over = over.assign(_s=size).sort_values(["tensors", "_s"]).head(1)
        rows.append(dict(
            family=fam, grows=grow, swept=len(d), fits=len(fits), memory=int((d.fit == "memory").sum()),
            labels=int((d.fit == "labels").sum()),
            fits_1s=int((fits.pred_a_s >= 1).sum()), fits_1s_device_bound=int((dev.pred_a_s >= 1).sum()),
            slowest_fit=top.circuit.iloc[0] if len(top) else "", slowest_fit_s=top.pred_a_s.iloc[0] if len(top) else None,
            slowest_fit_log2_flops=top.log2_flops.iloc[0] if len(top) else None,
            slowest_fit_gb=top.peak_copy_gb.iloc[0] if len(top) else None,
            slowest_fit_device_share=(top.device_s / (top.device_s + top.host_s)).iloc[0] if len(top) else None,
            largest_fit_log2_flops=fits.log2_flops.max() if len(fits) else None,
            smallest_not_fitting=first_over.circuit.iloc[0] if len(first_over) else "",
            largest_swept_tensors=int(d.tensors.max())))
    return pd.DataFrame(rows).sort_values("family")


def generators(pl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cand = pl[pl.role.isin(["candidate", "near"])]
    for (g, lim), d in cand.groupby(["generator", "time_limit"], dropna=False):
        ok = d[d.status == "ok"]
        rows.append(dict(generator=g, time_limit=lim, networks=len(d), plans=len(ok),
                         stopped=int(d.status.str.startswith("skipped").sum()),
                         fallback=int(ok.fallback.fillna(False).astype(bool).sum()),
                         fits=int((ok.fit == "fits").sum()), memory=int((ok.fit == "memory").sum()),
                         labels=int((ok.fit == "labels").sum()),
                         planning_median_s=d.planning_s.median(), planning_mean_s=d.planning_s.mean(),
                         planning_p90_s=d.planning_s.quantile(0.9), planning_max_s=d.planning_s.max(),
                         faster_than_mf=int((ok.pred_a_s < 0.973 * ok.mf_pred_s)[ok.fit == "fits"].sum()),
                         median_ratio_to_mf=(ok.pred_a_s / ok.mf_pred_s)[ok.fit == "fits"].median()))
    out = pd.DataFrame(rows)
    out["_o"] = out.generator.map(SEVEN.index)
    return out.sort_values(["time_limit", "_o"], ascending=[False, True], na_position="first").drop(columns="_o")


def per_network(pl: pd.DataFrame, limit_s: float) -> pd.DataFrame:
    """One row per network: what the seven generators (anytime ones at `limit_s`) give."""
    rows = []
    for c, d in pl.groupby("circuit"):
        d = d[d.time_limit.isna() | (d.time_limit == 10.0) & ~d.generator.isin(["fc", "tamaki", "jdrasil"])
              | (d.time_limit == limit_s) & d.generator.isin(["fc", "tamaki", "jdrasil"])]
        ok = d[(d.status == "ok") & (d.fit == "fits")]
        own = ok[~ok.fallback.fillna(False).astype(bool) | (ok.generator == "mf")]
        best = ok.sort_values("pred_a_s").head(1)
        rows.append(dict(circuit=c, generators_fit=ok.generator.nunique(), own_plans_fit=own.plan.nunique(),
                         fit_names=" ".join(g for g in SEVEN if g in set(ok.generator)),
                         planning_s=d.planning_s.sum(), gn_s=d.planning_s[d.generator == "gn"].sum(),
                         best_generator=best.generator.iloc[0] if len(best) else "",
                         best_pred_s=best.pred_a_s.iloc[0] if len(best) else None))
    return pd.DataFrame(rows)


def timing_seconds(d: pd.DataFrame, cap: float, bias: float) -> tuple[float, int]:
    """GPU seconds to time one network's block under the long-run rule, and the number of timings: every
    distinct plan that fits, at both limits, plus the MinFill plan twice more."""
    ok = d[(d.status == "ok") & (d.fit == "fits")].drop_duplicates("plan")
    t = (ok.pred_a_s * bias).tolist()
    mf = d[(d.generator == "mf") & (d.fit == "fits")].pred_a_s
    if len(mf):
        t += [mf.iloc[0] * bias] * 2
    return sum((1 + B.repeats_for(x, cap)) * x + OVERHEAD_S for x in t), len(t)


def size_list(cands: pd.DataFrame, pl: pd.DataFrame, cap: float, bias: float) -> pd.DataFrame:
    n10 = per_network(pl, 10.0).set_index("circuit")
    n1 = per_network(pl, 1.0).set_index("circuit")
    rows = []
    for r in cands.itertuples():
        if r.circuit not in n10.index:
            continue
        a, b = n10.loc[r.circuit], n1.loc[r.circuit]
        sec, k = timing_seconds(pl[pl.circuit == r.circuit], cap, bias)
        mf_s = r.pred_a_s * bias if r.fit == "fits" else None
        best = a.best_pred_s * bias if pd.notna(a.best_pred_s) else None
        save = (mf_s - best) if mf_s and best else None
        rows.append(dict(
            circuit=r.circuit, family=r.family, role=r.role, parameters=r.source, qubits=r.qubits, tensors=r.tensors,
            mf_fit=r.fit, mf_log2_flops=r.log2_flops, mf_peak_gb=r.peak_gb, mf_peak_copy_gb=r.peak_copy_gb,
            mf_pred_s=r.pred_a_s if r.fit == "fits" else None, mf_pred_corrected_s=mf_s,
            beyond_grid_share=r.beyond_grid_share, generators_fit_10s=int(a.generators_fit),
            generators_fit_1s=int(b.generators_fit), own_plans_fit_10s=int(a.own_plans_fit), fit_names_10s=a.fit_names,
            planning_10s_s=a.planning_s, planning_1s_s=b.planning_s, gn_s=a.gn_s,
            best_generator_10s=a.best_generator, best_pred_corrected_s=best,
            pred_saving_s=save, pred_saving_share=(save / mf_s) if save is not None else None,
            pred_breakeven_10s=(a.planning_s / save) if save and save > 0 else None,
            pred_breakeven_1s=(b.planning_s / (mf_s - b.best_pred_s * bias))
            if mf_s and pd.notna(b.best_pred_s) and mf_s - b.best_pred_s * bias > 0 else None,
            timings=k, timing_gpu_s=sec, timing_gpu_h=sec / 3600))
    return pd.DataFrame(rows)


def gn_table(pl: pd.DataFrame) -> pd.DataFrame:
    """Girvan-Newman's planning seconds by network size: the open benchmark's runs and the ones here."""
    g = pd.read_csv(R / "bench_generation.csv")
    c = pd.read_csv(R / "bench_circuits.csv")[["circuit", "tensors"]]
    old = g[(g.generator == "gn") & (g.repeat == 0)].merge(c, on="circuit")[["circuit", "tensors", "planning_s", "status"]]
    new = pl[pl.generator == "gn"][["circuit", "tensors", "planning_s", "status"]]
    d = pd.concat([old.assign(run="bench_v1"), new.assign(run="bl")])
    d["stopped"] = d.status.str.startswith("skipped")
    d = d[d.planning_s.notna()]
    edges = [0, 500, 1000, 1500, 2000, 3000, 5000, 12000, 10**7]
    d["size"] = pd.cut(d.tensors, edges, labels=[f"{a + 1}-{b}" for a, b in zip(edges, edges[1:])])
    out = d.groupby(["run", "size"], observed=True).agg(
        networks=("circuit", "size"), stopped=("stopped", "sum"), median_s=("planning_s", "median"),
        p90_s=("planning_s", lambda x: x.quantile(0.9)), max_s=("planning_s", "max"), sum_s=("planning_s", "sum"))
    return out.reset_index()


def gn_limits(pl: pd.DataFrame, bias: float) -> pd.DataFrame:
    """What a time limit on Girvan-Newman costs, on the networks whose MinFill plan fits: planning seconds of
    all seven (10 s limits) and the predicted time of the best plan that fits, when `gn` counts only where it
    finished within the limit. The runs here were stopped at 300 s, so that is the longest limit shown."""
    d = pl[pl.role.isin(["candidate", "near"])]
    d = d[d.time_limit.isna() | (d.time_limit == 10.0)]
    ok = d[(d.status == "ok") & (d.fit == "fits")]
    gn = d[d.generator == "gn"].set_index("circuit")
    rest = d[d.generator != "gn"].groupby("circuit").planning_s.sum()
    mf = ok[ok.generator == "mf"].set_index("circuit").pred_a_s * bias
    rows = []
    for lim in (0.0, 10.0, 30.0, 60.0, 120.0, 300.0):
        done = gn[(gn.status == "ok") & (gn.planning_s <= lim)].index
        use = ok[(ok.generator != "gn") | ok.circuit.isin(done)]
        best = use.groupby("circuit").pred_a_s.min() * bias
        g = gn[gn.plan.isin(use.plan) & gn.index.isin(done)]
        wins = int((g.pred_a_s * bias <= best.reindex(g.index) * 1.0001).sum())
        rows.append(dict(gn_limit_s=lim, networks=len(mf), gn_finished=len(done), gn_plan_fits=len(g),
                         gn_plan_is_best=wins, gn_s=gn.planning_s.clip(upper=lim).sum(),
                         planning_all_s=rest.sum() + gn.planning_s.clip(upper=lim).sum(),
                         planning_median_s=(rest + gn.planning_s.clip(upper=lim).reindex(rest.index)).median(),
                         mf_sum_s=mf.sum(), best_sum_s=best.reindex(mf.index).sum(),
                         saving_share=1 - best.reindex(mf.index).sum() / mf.sum()))
    return pd.DataFrame(rows)


def gn_limits_bench() -> pd.DataFrame:
    """The same question on the open benchmark, with measured times (`results/bench_table.csv`, hyperindex,
    standard limits, the circuits whose MinFill plan was timed): what a time limit on Girvan-Newman would have
    cost there."""
    t = pd.read_csv(R / "bench_table.csv")
    t = t[(t["mode"] == "hyper") & (t.time_limit.isna() | (t.time_limit == 10.0))]
    mf = t[(t.generator == "mf") & t["mean"].notna()].set_index("circuit")["mean"]
    t = t[t.circuit.isin(mf.index)]
    gn = t[t.generator == "gn"].set_index("circuit")
    rest = t[t.generator != "gn"].groupby("circuit").planning_s.sum()
    ok = t[t["mean"].notna()]
    rows = []
    for lim in (0.0, 10.0, 30.0, 60.0, 120.0, 600.0):
        done = gn[gn.planning_s <= lim].index
        use = ok[(ok.generator != "gn") | ok.circuit.isin(done)]
        best = use.groupby("circuit")["mean"].min().reindex(mf.index)
        gs = gn.planning_s.fillna(0).clip(upper=lim).reindex(mf.index).fillna(0)
        rows.append(dict(gn_limit_s=lim, networks=len(mf), gn_finished=len(done), gn_s=gs.sum(),
                         planning_all_s=rest.reindex(mf.index).sum() + gs.sum(), mf_sum_s=mf.sum(),
                         best_sum_s=best.sum(), saving_share=1 - best.sum() / mf.sum(),
                         breakeven_all=(rest.reindex(mf.index).sum() + gs.sum()) / (mf.sum() - best.sum())))
    return pd.DataFrame(rows)


def series(sw: pd.DataFrame) -> pd.DataFrame:
    """Per generated series (an RQC grid, QFT, ...): how far MinFill's plan fits."""
    rows = []
    d = S.distinct_networks(sw[sw.catalog_family & ~sw.series.str.startswith("qasm:") & (sw.fit != "error")])
    d = d.assign(size=d.circuit.str.extract(r"(\d+)$")[0].astype(int))
    for s, g in d.groupby("series"):
        g = g.sort_values("size")
        fits, over = g[g.fit == "fits"], g[g.fit != "fits"]
        top = fits.sort_values("pred_a_s").tail(1)
        rows.append(dict(series=s, qubits=int(g.qubits.max()) if s != "GHZ" and not s.startswith("QFT") else None,
                         size_min=g["size"].min(), size_max=g["size"].max(), networks=len(g), fits=len(fits),
                         first_not_fitting=over["size"].min() if len(over) else None,
                         last_fitting=fits["size"].max() if len(fits) else None,
                         fits_1s=int((fits.pred_a_s >= 1).sum()),
                         slowest_fit=top.circuit.iloc[0] if len(top) else "",
                         slowest_fit_s=top.pred_a_s.iloc[0] if len(top) else None,
                         slowest_fit_log2_flops=top.log2_flops.iloc[0] if len(top) else None))
    return pd.DataFrame(rows)


def slicing(sw: pd.DataFrame, limit: float, bias: float) -> pd.DataFrame:
    rows = []
    cat = S.distinct_networks(sw[sw.catalog_family])
    for fam, d in cat.groupby("family"):
        m = d[d.fit == "memory"]
        if not len(m) and not (d.fit == "labels").any():
            continue
        t = m.pred_a_s * bias
        need = np.ceil(np.log2(m.peak_copy_gb / limit)).clip(lower=1)
        rows.append(dict(family=fam, networks_over_memory=len(m), over_52_labels=int((d.fit == "labels").sum()),
                         unsliced_1_to_60_s=int(t.between(1, 60).sum()), unsliced_over_60_s=int((t > 60).sum()),
                         unsliced_max_s=t.max() if len(t) else None, log2_flops_max=m.log2_flops.max(),
                         sliced_indices_min_median=need.median() if len(m) else None,
                         sliced_indices_min_max=need.max() if len(m) else None,
                         peak_gb_max=m.peak_copy_gb.max() if len(m) else None))
    return pd.DataFrame(rows)


def options(sl: pd.DataFrame, a) -> pd.DataFrame:
    """Three ways to spend the stage 2 budget. A network's cost is its block's GPU seconds; the reference
    session times every network, a second session a fifth of them, and the cotengra extension is costed as
    three more plans per network on `--cotengra-share` of them."""
    c = sl[(sl.role == "candidate") & (sl.mf_fit == "fits")].copy()
    c["device_bound"] = c.beyond_grid_share > 0.3
    f = sl[(sl.role == "frontier") & (sl.generators_fit_10s > 0)]

    def pick(d, per_family, per_series=None):
        d = d.sort_values("mf_pred_corrected_s")
        out = []
        for fam, x in d.groupby("family"):
            if fam == "RQC" and per_series:
                grid = x.parameters.str.extract(r"rows=(\d+),cols=(\d+)").agg("x".join, axis=1)
                x = pd.concat([S.thin(y.rename(columns={"mf_pred_corrected_s": "pred_a_s"}), per_series)
                               .rename(columns={"pred_a_s": "mf_pred_corrected_s"}) for _, y in x.groupby(grid)])
            else:
                x = S.thin(x.rename(columns={"mf_pred_corrected_s": "pred_a_s"}), per_family).rename(
                    columns={"pred_a_s": "mf_pred_corrected_s"})
            out.append(x)
        return pd.concat(out) if out else d

    sets = {
        "A: every family, shallow": pd.concat([pick(c, 3, 1), pick(sl[sl.role == "near"], 1)]),
        "B: arithmetic-bound only, deep": pick(c[c.device_bound], 4, 4),
        "C: every network of the list with a plan that fits": pd.concat([c, sl[sl.role == "near"], f]),
    }
    rows = []
    for name, d in sets.items():
        d = d.drop_duplicates("circuit")
        ref = d.timing_gpu_s.sum()
        second = 0.2 * ref
        cot = a.cotengra_share * (d.mf_pred_corrected_s.fillna(d.best_pred_corrected_s)
                                  .map(lambda t: 3 * ((1 + B.repeats_for(t, a.cap)) * t + OVERHEAD_S))).sum()
        rows.append(dict(option=name, networks=len(d), families=d.family.nunique(),
                         rqc_grids=d.parameters.str.extract(r"(rows=\d+,cols=\d+)")[0].nunique(),
                         mf_s_min=d.mf_pred_corrected_s.min(), mf_s_median=d.mf_pred_corrected_s.median(),
                         mf_s_max=d.mf_pred_corrected_s.max(), timings=int(d.timings.sum()),
                         planning_cpu_h=d.planning_10s_s.sum() / 3600, reference_gpu_h=ref / 3600,
                         second_session_gpu_h=second / 3600, cotengra_gpu_h=cot / 3600,
                         total_gpu_h=(ref + second + cot) / 3600, circuits=" ".join(d.circuit)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-gb", type=float, default=B.FIT_GB)
    ap.add_argument("--bias", type=float, default=1.0, help="measured / predicted seconds, from the probes")
    ap.add_argument("--cap", type=float, default=120.0, help="measured seconds per plan (the long-run rule)")
    ap.add_argument("--cotengra-share", type=float, default=0.5)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)
    sw = pd.read_csv(R / "bl_sweep.csv")
    sw["fit"] = S.classify(sw, a.limit_gb)
    fam = families(S.distinct_networks(sw), a.limit_gb)
    fam.to_csv(R / "bl_families.csv", index=False)
    print(fam.drop(columns=["grows"]).round(2).to_string())
    sl = slicing(sw, a.limit_gb, a.bias)
    sl.to_csv(R / "bl_slicing.csv", index=False)
    print(sl.round(2).to_string())
    se = series(sw)
    se.to_csv(R / "bl_series.csv", index=False)
    print(se.round(2).to_string())
    if not (R / "bl_planning.csv").exists():
        return
    pl = pd.read_csv(R / "bl_planning.csv")
    cands = pd.read_csv(R / "bl_candidates.csv")
    pl["fit"] = [("none" if not isinstance(h, str) else "labels" if isinstance(e, str) else
                  "fits" if g <= a.limit_gb else "memory")
                 for h, e, g in zip(pl.plan, pl.error, pl.peak_copy_gb)]
    pl = pl.merge(cands[["circuit", "role"]], on="circuit", how="left")
    mf = pl[pl.generator == "mf"].set_index("circuit").pred_a_s
    pl["mf_pred_s"] = pl.circuit.map(mf)
    gen = generators(pl)
    gen.to_csv(R / "bl_generators.csv", index=False)
    print(gen.round(2).to_string())
    gn = gn_table(pl)
    gn.to_csv(R / "bl_gn.csv", index=False)
    print(gn.round(1).to_string())
    gl = gn_limits(pl, a.bias)
    gl.to_csv(R / "bl_gn_limits.csv", index=False)
    print(gl.round(2).to_string())
    gb = gn_limits_bench()
    gb.to_csv(R / "bl_gn_limits_bench.csv", index=False)
    print(gb.round(3).to_string())
    lst = size_list(cands, pl, a.cap, a.bias)
    lst.to_csv(R / "bl_size_list.csv", index=False)
    fr = lst[lst.role == "frontier"]
    fr.to_csv(R / "bl_frontier.csv", index=False)
    show = ["circuit", "role", "qubits", "tensors", "mf_log2_flops", "mf_peak_copy_gb", "mf_pred_corrected_s",
            "generators_fit_10s", "generators_fit_1s", "planning_10s_s", "planning_1s_s", "best_generator_10s",
            "best_pred_corrected_s", "pred_breakeven_10s", "pred_breakeven_1s", "timing_gpu_h"]
    print(lst[show].round(2).to_string())
    op = options(lst, a)
    op.to_csv(R / "bl_options.csv", index=False)
    print(op.drop(columns="circuits").round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
