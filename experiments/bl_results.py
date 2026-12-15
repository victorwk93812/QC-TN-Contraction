"""Larger circuits, stage 2: analysis of the timed plans.

    PYTHONPATH=src .venv/bin/python experiments/bl_results.py [--gn-limit 30]

Reads `results/bl_timings.csv` (one row per timing record, from `bl_time.py collect`), `results/bl_planning.csv`
(the seven generators' runs), `results/bl_ext_cotengra_planning.csv` (extension: cotengra search) and
`results/bl_size_list.csv` (stage 1: roles and predictions), and writes `results/bl_res_*.csv`:

- `plans`: one row per generator run with the timing of its plan in the reference session (`s1`);
- `circuits`: one row per circuit and strategy: contraction time of the pick, saving against MinFill, planning
  seconds, overhead, break-even repeats N* = overhead / saving (as `src/notes/ext-full-process.md` defines them);
- `strategies`: the same summed per group of circuits, for a Girvan-Newman limit of `--gn-limit` seconds and for
  the 300 s the runs were given;
- `predicted`: per candidate, stage 1's predicted MinFill time, best plan, saving and break-even next to the
  measured ones;
- `frontier`: the networks whose MinFill plan doesn't fit: what ran, how fast, at what planning cost;
- `model`: the cost model's error per generator and kind of plan (stored calibration, uncorrected, and the
  session's own quick calibration), and how it ranks a circuit's plans;
- `memory`: attempted plans by generator and by the count with copies: ran or out of memory;
- `noise`: the MinFill plan's three timings within a block, and the second session against the first;
- `cotengra` and `cotengra_summary` (extension: cotengra search): its two plans per network against the best
  of seven.

Strategies. `minfill`: the MinFill plan. `best7`: all seven at the standard limits, the fastest plan that ran
(an oracle). `best7_1s`: the same with FlowCutter, Tamaki and Jdrasil at 1 s. `flops7`: all seven, the plan with
the fewest flops among those the memory rule lets through. `model7`: all seven, the plan with the smallest
predicted seconds among those. `mf_fc1`: MinFill and FlowCutter at 1 s, the faster of the two; `mf_fc1_model`:
the one the cost model predicts faster. A selector that picks a plan which then doesn't run falls back to the
MinFill plan (counted in `failed_picks`). A Girvan-Newman run over the limit gives no plan and costs the limit.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402

R = B.RESULTS
ANYTIME = ("fc", "tamaki", "jdrasil")
SEVEN = ("mf", "gn", "minfill_mrs", "minfillbg_mrs", "fc", "tamaki", "jdrasil")
RESOLVED = 0.027  # two plans of a block differ beyond the noise above this (open benchmark)
LABEL = "extension: cotengra search"


def join_runs(t: pd.DataFrame, p: pd.DataFrame, session: str) -> pd.DataFrame:
    """The generator runs `p` with the timing of each run's plan in `session` (`timing`: its status, or `none`)."""
    first = t[(t.session == session) & (t.role == "plan")].drop_duplicates(["circuit", "plan"]).set_index(["circuit", "plan"])
    cols = ["status", "n", "mean", "median", "min", "cv", "peak_copy_gb", "peak_gb", "log2_flops", "pred_a_s", "pred_b_s",
            "pred_here_s", "beyond_grid_share", "steps_beyond_grid", "compile_s", "node", "session_id"]
    cols = [c for c in cols if c in first]
    runs = p.merge(first[cols].rename(columns={"status": "timing"}), left_on=["circuit", "plan"], right_index=True,
                   how="left", suffixes=("_plan", ""))
    runs["timing"] = runs.timing.fillna("none")
    mf = runs[(runs.generator == "mf") & (runs.timing == "ok")].set_index("circuit")["mean"]
    runs["t_mf"] = runs.circuit.map(mf)
    return runs


def load_additions():
    """The networks added after the reference session (`bl_additions.py`), timed in session `a1`: their runs,
    with `group` `added: other gate draws` or `added: more depths` and `base` the reference network of a
    network with another seed."""
    t = pd.read_csv(R / "bl_timings_add.csv")
    runs = join_runs(t, pd.read_csv(R / "bl_add_planning.csv"), "a1")
    c = pd.read_csv(R / "bl_add_circuits.csv").set_index("circuit")
    runs["role"] = runs.circuit.map(c.kind)
    runs["group"] = runs.role.map({"seed": "added: other gate draws", "depth": "added: more depths"})
    runs["base"] = runs.circuit.map(c.base)
    runs["seed"] = runs.circuit.map(c.seed)
    return t, runs, c.reset_index()


def load(a):
    t = pd.read_csv(R / "bl_timings.csv")
    p = pd.read_csv(R / "bl_planning.csv")
    sl = pd.read_csv(R / "bl_size_list.csv")
    x = pd.read_csv(R / "bl_ext_cotengra_planning.csv") if (R / "bl_ext_cotengra_planning.csv").exists() else None
    runs = join_runs(t, p, a.session)
    meta = sl.set_index("circuit")
    runs["role"] = runs.circuit.map(meta.role)
    big = meta.beyond_grid_share > 0.3
    group = np.where(meta.role == "frontier", "frontier",
                     np.where(meta.role == "near", "near", np.where(big, "candidates, large steps", "candidates, small steps")))
    runs["group"] = runs.circuit.map(pd.Series(group, index=meta.index))
    return t, runs, sl, x


def seeds_table(ref_ct: pd.DataFrame, add_ct: pd.DataFrame, add_runs: pd.DataFrame, strategy: str = "best7") -> pd.DataFrame:
    """Per reference network built with other gate draws: MinFill time, best generator and saving for each
    seed, and whether they hold. A saving `holds` when the three draws' savings lie within 10 points; the best
    generator holds when it is the same one for every draw whose MinFill plan ran."""
    a = add_ct[(add_ct.strategy == strategy) & (add_ct.group == "added: other gate draws")].copy()
    info = add_runs.drop_duplicates("circuit").set_index("circuit")
    a["base"], a["seed"] = a.circuit.map(info.base), a.circuit.map(info.seed).astype(int)
    r = ref_ct[(ref_ct.strategy == strategy) & ref_ct.circuit.isin(a.base)].assign(seed=42)
    r["base"] = r.circuit
    d = pd.concat([r, a])
    rows = []
    for base, g in d.groupby("base"):
        g = g.sort_values("seed")
        row = dict(base=base)
        for s in g.itertuples():
            row.update({f"t_mf_{s.seed}": s.t_mf, f"best_{s.seed}": s.pick, f"time_{s.seed}": s.time,
                        f"saving_{s.seed}": s.saving_share, f"breakeven_{s.seed}": s.breakeven})
        ok = g[g.t_mf.notna()]
        row.update(draws_with_minfill=len(ok), same_best_generator=ok.pick.nunique() == 1 if len(ok) else None,
                   saving_min=ok.saving_share.min(), saving_max=ok.saving_share.max(),
                   saving_holds=bool(ok.saving_share.max() - ok.saving_share.min() <= 0.10) if len(ok) else None,
                   t_mf_spread=ok.t_mf.max() / ok.t_mf.min() if len(ok) else None)
        rows.append(row)
    return pd.DataFrame(rows)


def additions(a, ref_ct: pd.DataFrame, ref_runs: pd.DataFrame) -> None:
    """The additions on their own, the draws next to the reference network, and the combined picture."""
    t, runs, circ = load_additions()
    runs.to_csv(R / "bl_res_add_plans.csv", index=False)
    ct = pd.concat([circuits_table(runs, lim, a.limit_gb) for lim in (a.gn_limit, 300.0)], ignore_index=True)
    ct.to_csv(R / "bl_res_add_circuits.csv", index=False)
    st = summarise_groups(ct, [(g, d) for g, d in ct.groupby("group")])
    st.to_csv(R / "bl_res_add_strategies.csv", index=False)
    show = ["group", "gn_limit_s", "strategy", "circuits", "t_mf_sum", "time_sum", "saving_share_sum",
            "saving_share_median", "planning_median", "breakeven_set", "breakeven_median", "pays_within_1",
            "pays_within_10", "pays_within_30", "never", "failed_picks"]
    print(st[show].round(3).to_string())
    lim = ct.gn_limit_s == a.gn_limit
    sd = seeds_table(ref_ct[ref_ct.gn_limit_s == a.gn_limit], ct[lim], runs)
    sd.to_csv(R / "bl_res_seeds.csv", index=False)
    print(sd.round(3).to_string())
    # combined: the reference set's large-step candidates and the added depths (one draw each, seed 42); the
    # networks with other draws are repeats of reference networks and stay out of the sums
    ref = ref_ct[ref_ct.group == "candidates, large steps"]
    dep = ct[ct.group == "added: more depths"]
    both = pd.concat([ref, dep])
    cb = summarise_groups(both, [("reference: candidates, large steps", ref), ("added: more depths", dep),
                                 ("combined", both)])
    cb.to_csv(R / "bl_res_combined.csv", index=False)
    print(cb[show].round(3).to_string())
    mem = memory_table(t, "a1")
    mem.to_csv(R / "bl_res_add_memory.csv", index=False)
    mt, rk = model_table(runs, None)
    mt.to_csv(R / "bl_res_add_model.csv", index=False)
    print(mt[mt.set == "all"].round(3).to_string())
    nz = noise_table(t, "a1")
    nz.to_csv(R / "bl_res_add_noise.csv", index=False)
    print(nz.round(4).to_string())


def pool(d: pd.DataFrame, anytime_limit: float, gn_limit: float) -> pd.DataFrame:
    """One circuit's runs for a strategy that runs all seven: the anytime solvers at `anytime_limit`, the rest
    as they are; `planning` is what each run costs, `usable` whether it gives a plan."""
    keep = d.time_limit.isna() | (~d.generator.isin(ANYTIME) & (d.time_limit == 10.0)) | \
        (d.generator.isin(ANYTIME) & (d.time_limit == anytime_limit))
    d = d[keep].copy()
    gn = d.generator == "gn"
    late = gn & ((d.planning_s > gn_limit) | (d.status != "ok"))
    d["planning"] = np.where(gn, d.planning_s.clip(upper=gn_limit), d.planning_s)
    d["usable"] = (d.status == "ok") & ~late
    return d


def evaluate(d: pd.DataFrame, how: str, limit_gb: float) -> dict:
    """The pick of a strategy among the runs `d` (from `pool`)."""
    u = d[d.usable]
    ran = u[u.timing == "ok"]
    mf = d[d.generator == "mf"]
    t_mf = mf["mean"].iloc[0] if len(mf) and mf.timing.iloc[0] == "ok" else np.nan
    out = dict(planning=d.planning.sum(), select_s=0.0, failed=False, pick="", time=np.nan)
    if how == "oracle":
        if len(ran):
            b = ran.sort_values("mean").iloc[0]
            out.update(pick=b.generator, time=b["mean"])
        return out
    cand = u[u.peak_copy_gb_plan.notna() & (u.peak_copy_gb_plan <= limit_gb)]  # compiles, passes the memory rule
    out["select_s"] = float(u.drop_duplicates("plan").compile_s.fillna(0).sum())
    if not len(cand):
        return out
    key = {"flops": "log2_flops_plan", "model": "pred_a_s_plan"}[how]
    b = cand.sort_values([key, "generator"]).iloc[0]
    if b.timing == "ok":
        out.update(pick=b.generator, time=b["mean"])
    else:
        out.update(pick=b.generator, failed=True, time=t_mf)
    return out


def strategies(d: pd.DataFrame, gn_limit: float, limit_gb: float) -> dict[str, dict]:
    p10, p1 = pool(d, 10.0, gn_limit), pool(d, 1.0, gn_limit)
    mf = p10[p10.generator == "mf"]
    two = p1[p1.generator.isin(["mf", "fc"])]
    return {
        "minfill": evaluate(mf, "oracle", limit_gb),
        "best7": evaluate(p10, "oracle", limit_gb),
        "best7_1s": evaluate(p1, "oracle", limit_gb),
        "flops7": evaluate(p10, "flops", limit_gb),
        "model7": evaluate(p10, "model", limit_gb),
        "model7_1s": evaluate(p1, "model", limit_gb),
        "mf_fc1": evaluate(two, "oracle", limit_gb),
        "mf_fc1_model": evaluate(two, "model", limit_gb),
    }


def circuits_table(runs: pd.DataFrame, gn_limit: float, limit_gb: float) -> pd.DataFrame:
    rows = []
    for c, d in runs.groupby("circuit", sort=False):
        s = strategies(d, gn_limit, limit_gb)
        base = s["minfill"]
        for name, r in s.items():
            fixed = r["planning"] + r["select_s"]
            saving = base["time"] - r["time"]
            over = fixed - base["planning"]
            rows.append(dict(circuit=c, group=d.group.iloc[0], family=d.family.iloc[0], tensors=d.tensors.iloc[0],
                             gn_limit_s=gn_limit, strategy=name, pick=r["pick"], failed_pick=r["failed"],
                             t_mf=base["time"], time=r["time"], saving_s=saving,
                             saving_share=saving / base["time"] if base["time"] > 0 else np.nan,
                             planning_s=r["planning"], select_s=r["select_s"], overhead_s=over,
                             breakeven=(over / saving) if saving > 0 and over > 0 else (0.0 if over <= 0 and saving >= 0 else np.inf)))
    return pd.DataFrame(rows)


def summarise(ct: pd.DataFrame) -> pd.DataFrame:
    groups = [(g, d) for g, d in ct.groupby("group")]
    cand = ct[ct.group.str.startswith("candidates")]
    groups.append(("candidates, all", cand))
    return summarise_groups(ct, groups)


def summarise_groups(ct: pd.DataFrame, groups) -> pd.DataFrame:
    """Per group of circuits (name, rows of a circuits table), Girvan-Newman limit and strategy: the sums, the
    set's break-even (summed overhead / summed saving) and the per-circuit distribution."""
    rows = []
    for g, d in groups:
        d = d[d.t_mf.notna()]
        for (lim, s), x in d.groupby(["gn_limit_s", "strategy"], sort=False):
            y = x[x.time.notna()]
            fin = y.breakeven[np.isfinite(y.breakeven)]
            rows.append(dict(group=g, gn_limit_s=lim, strategy=s, circuits=len(y), t_mf_sum=y.t_mf.sum(),
                             time_sum=y.time.sum(), saving_share_sum=1 - y.time.sum() / y.t_mf.sum(),
                             saving_share_median=y.saving_share.median(),
                             faster_than_mf=int((y.saving_share > RESOLVED).sum()),
                             slower_than_mf=int((y.saving_share < -RESOLVED).sum()),
                             planning_sum=y.planning_s.sum(), planning_median=y.planning_s.median(),
                             breakeven_set=(y.overhead_s.sum() / y.saving_s.sum()) if y.saving_s.sum() > 0 else np.inf,
                             breakeven_median=y.breakeven.median(), pays_within_1=int((fin <= 1).sum()),
                             pays_within_10=int((fin <= 10).sum()), pays_within_30=int((fin <= 30).sum()),
                             pays_within_100=int((fin <= 100).sum()), never=int((~np.isfinite(y.breakeven)).sum()),
                             failed_picks=int(y.failed_pick.sum())))
    return pd.DataFrame(rows)


def predicted_table(ct: pd.DataFrame, runs: pd.DataFrame, sl: pd.DataFrame, bias: float) -> pd.DataFrame:
    """Stage 1's predictions for the candidates next to the measurements (seven generators, standard limits,
    Girvan-Newman as it ran in stage 1's table: up to 300 s)."""
    m = ct[(ct.strategy == "best7")].set_index("circuit")
    s = sl[sl.role.isin(["candidate", "near"])].set_index("circuit")
    rows = []
    for c in s.index.intersection(m.index):
        r, z = m.loc[c], s.loc[c]
        if not np.isfinite(r.t_mf):
            continue
        best_pred = z.best_pred_corrected_s / bias
        rows.append(dict(circuit=c, group=r.group, mf_pred_s=z.mf_pred_s, mf_pred_corrected_s=z.mf_pred_corrected_s,
                         mf_measured_s=r.t_mf, mf_error=z.mf_pred_s / r.t_mf - 1,
                         best_pred_generator=z.best_generator_10s, best_pred_s=best_pred,
                         best_measured_generator=r.pick, best_measured_s=r.time,
                         saving_pred_share=z.pred_saving_share, saving_measured_share=r.saving_share,
                         breakeven_pred=z.pred_breakeven_10s, breakeven_measured=r.breakeven,
                         planning_s=r.planning_s))
    return pd.DataFrame(rows)


def frontier_table(runs: pd.DataFrame, ct: pd.DataFrame) -> pd.DataFrame:
    rows = []
    f = runs[runs.group == "frontier"]
    for c, d in f.groupby("circuit", sort=False):
        ok = d[d.timing == "ok"]
        std = ok[ok.time_limit.isna() | (ok.time_limit == 10.0)]
        b = ok.sort_values("mean").head(1)
        mf = d[d.generator == "mf"].iloc[0]
        row = dict(circuit=c, family=d.family.iloc[0], qubits=d.qubits.iloc[0], tensors=d.tensors.iloc[0],
                   mf_peak_copy_gb=mf.peak_copy_gb_plan, mf_error=mf.error,
                   attempted=int(d.drop_duplicates("plan").timing.isin(["ok", "oom", "slow"]).sum()),
                   ran=int(ok.plan.nunique()), out_of_memory=int(d[d.timing == "oom"].plan.nunique()),
                   generators_ran=" ".join(g for g in SEVEN if g in set(std.generator)),
                   generators_ran_1s=" ".join(g for g in ANYTIME if g in set(ok[ok.time_limit == 1.0].generator)),
                   fastest=b.generator.iloc[0] if len(b) else "", fastest_limit=b.time_limit.iloc[0] if len(b) else None,
                   fastest_s=b["mean"].iloc[0] if len(b) else None)
        for s in ("best7", "best7_1s", "model7"):
            r = ct[(ct.circuit == c) & (ct.strategy == s)].iloc[0]
            row.update({f"{s}_s": r.time, f"{s}_planning_s": r.planning_s, f"{s}_pick": r.pick})
        rows.append(row)
    return pd.DataFrame(rows)


def model_table(runs: pd.DataFrame, x) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prediction error per distinct timed plan, by generator and by kind of plan; ranking within a circuit."""
    d = runs[runs.timing == "ok"].drop_duplicates(["circuit", "plan"]).copy()
    if x is not None and "x_timing" in x:
        e = x[x.x_timing == "ok"].rename(columns={"x_mean": "mean"})
        d = pd.concat([d, e.assign(group=LABEL)], ignore_index=True)
    d["kind"] = np.where(d.beyond_grid_share > 0.3, "large steps (over 30% of the time beyond the grid)", "small steps")
    rows = []
    cuts = [("all", d)] + [(f"generator {g}", y) for g, y in d.groupby("generator")]
    for name, y in cuts:
        for kind, z in list(y.groupby("kind")) + [("all", y)]:
            row = dict(set=name, kind=kind, plans=len(z))
            for cal in ("a", "b", "here"):
                if f"pred_{cal}_s" in z and z[f"pred_{cal}_s"].notna().any():
                    err = z[f"pred_{cal}_s"] / z["mean"] - 1
                    row.update({f"{cal}_median": err.median(), f"{cal}_p10": err.quantile(0.1),
                                f"{cal}_p90": err.quantile(0.9), f"{cal}_abs_median": err.abs().median(),
                                f"{cal}_within_20pct": float((err.abs() <= 0.2).mean())})
            rows.append(row)
    rank = []
    for c, y in d[d.group != LABEL].groupby("circuit"):
        if len(y) < 3:
            continue
        best = y["mean"].min()
        for cal in ("a", "here"):
            if f"pred_{cal}_s" not in y or y[f"pred_{cal}_s"].isna().any():
                continue
            pick = y.sort_values(f"pred_{cal}_s").iloc[0]
            fl = y.sort_values("log2_flops").iloc[0]
            rank.append(dict(circuit=c, group=y.group.iloc[0], calibration=cal, plans=len(y),
                             spread=y["mean"].max() / best,
                             spearman_model=y[f"pred_{cal}_s"].corr(y["mean"], method="spearman"),
                             spearman_flops=y.log2_flops.corr(y["mean"], method="spearman"),
                             same_best_model=bool(pick["mean"] <= best * (1 + 1e-9)),
                             regret_model=pick["mean"] / best - 1, regret_flops=fl["mean"] / best - 1))
    return pd.DataFrame(rows), pd.DataFrame(rank)


def memory_table(t: pd.DataFrame, session: str) -> pd.DataFrame:
    d = t[(t.session == session) & (t.role == "plan") & t.status.isin(["ok", "oom"])]
    edges = [0, 8, 11, 13.0, 13.65, 14.5, 15.8]
    d = d.assign(band=pd.cut(d.peak_copy_gb, edges))
    rows = []
    for name, y in [("all", d), ("MinFill", d[d.generator == "mf"]), ("other generators", d[d.generator != "mf"])] + \
            [(g, y) for g, y in d.groupby("generator")]:
        for band, z in y.groupby("band", observed=True):
            rows.append(dict(plans=name, count_with_copies_gb=str(band), ran=int((z.status == "ok").sum()),
                             out_of_memory=int((z.status == "oom").sum())))
        rows.append(dict(plans=name, count_with_copies_gb="largest that ran / smallest out of memory",
                         ran=y[y.status == "ok"].peak_copy_gb.max(), out_of_memory=y[y.status == "oom"].peak_copy_gb.min()))
    return pd.DataFrame(rows)


def noise_table(t: pd.DataFrame, session: str) -> pd.DataFrame:
    rows = []
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else np.nan  # noqa: E731
    c = t[(t.session == session) & t.control.notna() & (t.status == "ok")]
    pairs, drift = [], []
    for _, y in c.groupby(["session_id", "circuit"]):
        m = dict(zip(y.control, y["mean"]))
        pairs += [abs(u - v) / ((u + v) / 2) for u, v in itertools.combinations(m.values(), 2)]
        if "start" in m and "end" in m:
            drift.append(m["end"] / m["start"] - 1)
    rows.append(dict(level="within a block: the MinFill plan's three timings, pairwise", pairs=len(pairs),
                     median=q(pairs, 50), p90=q(pairs, 90), p95=q(pairs, 95), max=max(pairs, default=np.nan),
                     note=f"start to end drift, median {np.median(drift):+.2%}" if drift else ""))
    for lo, hi in ((0, 1), (1, 3), (3, 100)):
        sel = []
        for _, y in c[(c["mean"] >= lo) & (c["mean"] < hi)].groupby(["session_id", "circuit"]):
            sel += [abs(u - v) / ((u + v) / 2) for u, v in itertools.combinations(y["mean"], 2)]
        rows.append(dict(level=f"within a block, MinFill run time {lo} to {hi} s", pairs=len(sel), median=q(sel, 50),
                         p90=q(sel, 90), p95=q(sel, 95), max=max(sel, default=np.nan), note=""))
    p = t[(t.role == "plan") & (t.status == "ok")]
    a, b = p[p.session == session].set_index(["circuit", "plan"]), p[p.session != session].set_index(["circuit", "plan"])
    j = a.join(b, how="inner", lsuffix="_1", rsuffix="_2")
    if len(j):
        mf = p[p.control == "start"].set_index(["session", "circuit"])["mean"]
        ab = (j.mean_2 - j.mean_1).abs() / ((j.mean_1 + j.mean_2) / 2)
        rows.append(dict(level="across sessions, times (another node)", pairs=len(ab), median=q(ab, 50), p90=q(ab, 90),
                         p95=q(ab, 95), max=ab.max(), note=f"second / first, median {np.median(j.mean_2 / j.mean_1):.3f}"))
        m1 = j.index.get_level_values(0).map(lambda c: mf.get((session, c), np.nan))
        m2 = [mf.get((s, c), np.nan) for s, c in zip(j.session_2, j.index.get_level_values(0))]
        r1, r2 = j.mean_1.to_numpy() / np.asarray(m1, float), j.mean_2.to_numpy() / np.asarray(m2, float)
        ok = np.isfinite(r1) & np.isfinite(r2)
        rel = np.abs(r2[ok] - r1[ok]) / ((r1[ok] + r2[ok]) / 2)
        rows.append(dict(level="across sessions, times relative to the block's MinFill time", pairs=int(ok.sum()),
                         median=q(rel, 50), p90=q(rel, 90), p95=q(rel, 95), max=rel.max() if len(rel) else np.nan, note=""))
    return pd.DataFrame(rows)


def cotengra_tables(t: pd.DataFrame, runs: pd.DataFrame, x: pd.DataFrame, ct: pd.DataFrame, session: str, limit_gb: float):
    """Extension: cotengra search. Its two plans per network against the best of seven (standard limits)."""
    first = t[(t.session == session) & (t.role == "plan")].drop_duplicates(["circuit", "plan"]).set_index(["circuit", "plan"])
    x = x.merge(first[["status", "mean", "n", "pred_here_s"]].rename(columns={"status": "x_timing", "mean": "x_mean"}),
                left_on=["circuit", "plan"], right_index=True, how="left")
    x["x_timing"] = x.x_timing.fillna("none")
    best = ct[ct.strategy == "best7"].set_index("circuit")
    grp = runs.drop_duplicates("circuit").set_index("circuit").group
    rows = []
    for c, d in x.groupby("circuit", sort=False):
        b = best.loc[c]
        row = dict(label=LABEL, circuit=c, group=grp.get(c), t_mf=b.t_mf, best7_s=b.time, best7_pick=b.pick,
                   best7_planning_s=b.planning_s)
        for g, r in d.set_index("generator").iterrows():
            k = g.replace("cotengra_", "")
            row.update({f"{k}_planning_s": r.planning_s, f"{k}_trials": r.trials, f"{k}_fit": r.fit,
                        f"{k}_peak_copy_gb": r.peak_copy_gb, f"{k}_pred_s": r.pred_a_s, f"{k}_timing": r.x_timing,
                        f"{k}_s": r.x_mean if r.x_timing == "ok" else np.nan})
        rows.append(row)
    d = pd.DataFrame(rows)
    out = []
    for g, y in list(d.groupby("group")) + [("all", d)]:
        row = dict(label=LABEL, group=g, networks=len(y), best7_ran=int(y.best7_s.notna().sum()),
                   best7_planning_median=y.best7_planning_s.median())
        for k in ("flops", "seconds"):
            ran = y[f"{k}_s"].notna()
            both = ran & y.best7_s.notna()
            ratio = (y[f"{k}_s"] / y.best7_s)[both]
            row.update({f"{k}_ran": int(ran.sum()), f"{k}_fit_by_rule": int((y[f"{k}_fit"] == "fits").sum()),
                        f"{k}_planning_median": y[f"{k}_planning_s"].median(), f"{k}_trials_median": y[f"{k}_trials"].median(),
                        f"{k}_ran_where_best7_did_not": int((ran & y.best7_s.isna()).sum()),
                        f"{k}_faster_than_best7": int((ratio < 1 - RESOLVED).sum()),
                        f"{k}_slower_than_best7": int((ratio > 1 + RESOLVED).sum()),
                        f"{k}_ratio_to_best7_median": ratio.median(),
                        f"{k}_sum_s": y[f"{k}_s"][both].sum(), f"best7_sum_where_{k}_ran": y.best7_s[both].sum(),
                        f"{k}_faster_than_mf": int(((y[f"{k}_s"] / y.t_mf)[ran & y.t_mf.notna()] < 1 - RESOLVED).sum())})
        both = y.flops_s.notna() & y.seconds_s.notna()
        r = (y.seconds_s / y.flops_s)[both]
        row.update(both_ran=int(both.sum()), seconds_faster_than_flops=int((r < 1 - RESOLVED).sum()),
                   seconds_slower_than_flops=int((r > 1 + RESOLVED).sum()), seconds_to_flops_median=r.median())
        out.append(row)
    return d, pd.DataFrame(out), x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="s1")
    ap.add_argument("--gn-limit", type=float, default=30.0)
    ap.add_argument("--limit-gb", type=float, default=B.FIT_GB, help="the memory rule a selector applies")
    ap.add_argument("--bias", type=float, default=1.12, help="the factor stage 1's corrected predictions carry")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    t, runs, sl, x = load(a)
    runs.to_csv(R / "bl_res_plans.csv", index=False)
    ct = pd.concat([circuits_table(runs, lim, a.limit_gb) for lim in (a.gn_limit, 300.0)], ignore_index=True)
    ct.to_csv(R / "bl_res_circuits.csv", index=False)
    st = summarise(ct)
    st.to_csv(R / "bl_res_strategies.csv", index=False)
    show = ["group", "gn_limit_s", "strategy", "circuits", "t_mf_sum", "time_sum", "saving_share_sum",
            "saving_share_median", "planning_median", "breakeven_set", "breakeven_median", "pays_within_10",
            "pays_within_30", "never", "failed_picks"]
    print(st[show].round(3).to_string())
    main_ct = ct[ct.gn_limit_s == 300.0]
    pr = predicted_table(main_ct, runs, sl, a.bias)
    pr.to_csv(R / "bl_res_predicted.csv", index=False)
    print(pr.round(3).to_string())
    fr = frontier_table(runs, ct[ct.gn_limit_s == a.gn_limit])
    fr.to_csv(R / "bl_res_frontier.csv", index=False)
    print(fr.round(3).to_string())
    xt = None
    if x is not None:
        cd, cs, xt = cotengra_tables(t, runs, x, ct[ct.gn_limit_s == a.gn_limit], a.session, a.limit_gb)
        cd.to_csv(R / "bl_res_cotengra.csv", index=False)
        cs.to_csv(R / "bl_res_cotengra_summary.csv", index=False)
        print(cs.round(3).T.to_string())
    mt, rk = model_table(runs, xt)
    mt.to_csv(R / "bl_res_model.csv", index=False)
    rk.to_csv(R / "bl_res_ranking.csv", index=False)
    print(mt.round(3).to_string())
    if len(rk):
        print(rk.groupby(["group", "calibration"]).agg(
            circuits=("circuit", "size"), spread=("spread", "median"), spearman_model=("spearman_model", "median"),
            spearman_flops=("spearman_flops", "median"), same_best=("same_best_model", "mean"),
            regret_model=("regret_model", "mean"), regret_flops=("regret_flops", "mean")).round(3).to_string())
    mem = memory_table(t, a.session)
    mem.to_csv(R / "bl_res_memory.csv", index=False)
    print(mem.round(2).to_string())
    nz = noise_table(t, a.session)
    nz.to_csv(R / "bl_res_noise.csv", index=False)
    print(nz.round(4).to_string())
    if (R / "bl_timings_add.csv").exists():
        additions(a, ct, runs)


if __name__ == "__main__":
    sys.exit(main())
