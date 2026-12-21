"""Extra baseline: gate-order plan. Analysis of session `g1` (`bl_gate_order.py analyze`).

Every comparison is within one network's block on one GPU: MinFill's plan, the fastest plan of the seven from
the reference session (`best7`; MinFill's own time where that plan is MinFill's), and the gate-order plan in
hyperindex mode (primary) and in dense mode (extra). Tables, all labelled "extra baseline: gate-order plan":

- `results/bl_res_gate_order.csv`: per network the times, ratios, which plan is fastest, the amplitudes'
  agreement, sizes and predictions of the gate-order plan;
- `bl_res_gate_order_summary.csv`: per group and per bin of qubits and of tensors: sums of MinFill, best of
  seven, best of seven plus gate order, and on how many networks gate order is the fastest;
- `bl_res_gate_order_strategies.csv`: the reference set's strategies with gate order added (`gate_order`: that
  plan alone; `mf_gate`: the faster of MinFill's and the gate-order plan; `best7_gate`: the fastest of the
  seven's and the gate-order plan), from this session's times, next to the reference session's rows;
- `bl_res_gate_order_model.csv`: predicted against measured seconds of the gate-order plans by mode and qubits;
- `bl_res_gate_order_memory.csv`: the gate-order plans by qubits: live tensors by the executor's count, with
  copies, 5 x 2^n x 8 bytes, and whether the plan ran.

A plan is `faster` than another when its mean is lower by more than 2.7% (the benchmark's within-block
resolution).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402

R = B.RESULTS
LABEL = "extra baseline: gate-order plan"
RESOLVED = 0.027
QUBIT_BINS = [0, 18, 22, 25, 28, 36, 1000]
QUBIT_LABELS = ["16 to 18", "19 to 22", "24, 25", "27, 28", "30 to 36", "over 36"]


def per_network() -> pd.DataFrame:
    t = pd.read_csv(R / "bl_gate_order_timings.csv").sort_values(["session", "position"])  # g1 before the pilot p1
    p = pd.read_csv(R / "bl_gate_order_plans.csv").set_index("circuit")
    full = set(t[t.session == "g1"].circuit)
    t = t[(t.session == "g1") | ~t.circuit.isin(full)]  # the pilot's timing only where the full run has none
    rows = []
    for c, d in t.groupby("circuit", sort=False):
        g = p.loc[c]
        row = dict(label=LABEL, circuit=c, group=g.group, family=g.family, qubits=int(g.qubits), tensors=int(g.tensors),
                   node=d.node.iloc[0], gate_planning_s=g.planning_s, gate_steps=int(g.n_steps),
                   mf_planning_s=g.mf_planning_s, best7_generator=g.best7_generator if isinstance(g.best7_generator, str) else "",
                   mf_s1=g.mf_s1, best7_s1=g.best7_s1, session=d.session.iloc[0])
        get = lambda what, mode: d[(d.what == what) & (d["mode"] == mode)]  # noqa: E731
        res = {}
        for key, what, mode in (("mf", "mf", "hyper"), ("best7", "best7", "hyper"), ("gate_hyper", "gate_order", "hyper"),
                                ("gate_dense", "gate_order", "dense")):
            x = get(what, mode)
            if len(x):
                x = x.iloc[0]
                row[f"{key}_status"] = x.status
                row[f"{key}_s"] = x["mean"] if x.status == "ok" else np.nan
                row[f"{key}_n"] = x.n
                if x.status == "ok":
                    res[key] = complex(x.result_re, x.result_im)
                if key.startswith("gate"):
                    for k in ("log2_max_el", "peak_gb", "peak_copy_gb", "pred_a_s", "pred_here_s", "beyond_grid_share",
                              "top_terms", "log2_flops"):
                        row[f"{key}_{k}"] = x.get(k)
            else:
                row[f"{key}_status"] = "none"
                row[f"{key}_s"] = np.nan
        if row["best7_generator"] == "mf" or (row["best7_status"] == "none" and row["best7_generator"]):
            row["best7_s"] = row["mf_s"]  # the fastest plan of the seven is MinFill's: one timing
        ref = res.get("mf", res.get("best7"))
        for key in ("gate_hyper", "gate_dense"):
            if key in res and ref is not None:
                row[f"{key}_amplitude_diff"] = abs(res[key] - ref) / abs(ref) if abs(ref) > 0 else abs(res[key])
        row["amplitude_abs"] = abs(ref) if ref is not None else (abs(res["gate_hyper"]) if "gate_hyper" in res else np.nan)
        times = {k: row[f"{k}_s"] for k in ("best7", "gate_hyper") if np.isfinite(row[f"{k}_s"])}
        if times:
            best = min(times, key=times.get)
            other = [v for k, v in times.items() if k != best]
            clear = not other or times[best] < min(other) * (1 - RESOLVED)
            row["fastest"] = {"best7": "seven", "gate_hyper": "gate order"}[best] if clear else "tie"
            if len(times) == 1:
                row["fastest"] += " (only plan that ran)"
        else:
            row["fastest"] = "none ran"
        row["gate_over_best7"] = row["gate_hyper_s"] / row["best7_s"]
        row["gate_over_mf"] = row["gate_hyper_s"] / row["mf_s"]
        row["dense_over_hyper"] = row["gate_dense_s"] / row["gate_hyper_s"]
        row["with_gate_s"] = np.nanmin([row["best7_s"], row["gate_hyper_s"]]) if times else np.nan
        row["with_gate_both_modes_s"] = np.nanmin([row["best7_s"], row["gate_hyper_s"], row["gate_dense_s"]]) if times else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = d.assign(qubit_bin=pd.cut(d.qubits, QUBIT_BINS, labels=QUBIT_LABELS),
                 tensor_bin=np.where(d.tensors <= 2000, "up to 2000 tensors", "over 2000 tensors"))
    cuts = [("group", g, x) for g, x in d.groupby("group")]
    ref = d[d.group == "candidates, large steps"]
    cuts += [("reference set, by qubits", str(g), x) for g, x in ref.groupby("qubit_bin", observed=True)]
    cuts += [("reference set, by tensors", g, x) for g, x in ref.groupby("tensor_bin")]
    fr = d[d.group == "frontier"]
    cuts += [("frontier, by qubits", str(g), x) for g, x in fr.groupby("qubit_bin", observed=True)]
    for kind, name, x in cuts:
        both = x[x.mf_s.notna()]
        rows.append(dict(
            label=LABEL, cut=kind, bin=name, networks=len(x), minfill_ran=len(both),
            gate_ran=int(x.gate_hyper_s.notna().sum()), gate_out_of_memory=int((x.gate_hyper_status == "oom").sum()),
            gate_not_attempted=int((x.gate_hyper_status == "skipped").sum()),
            gate_fastest=int(x.fastest.str.startswith("gate order").sum()),
            seven_fastest=int(x.fastest.str.startswith("seven").sum()), tie=int((x.fastest == "tie").sum()),
            gate_only_plan=int((x.fastest == "gate order (only plan that ran)").sum()),
            none_ran=int((x.fastest == "none ran").sum()),
            gate_faster_than_mf=int((both.gate_hyper_s < both.mf_s * (1 - RESOLVED)).sum()),
            mf_sum_s=both.mf_s.sum(), best7_sum_s=both.best7_s.sum(), gate_sum_s=both.gate_hyper_s.sum(),
            gate_ran_with_mf=int(both.gate_hyper_s.notna().sum()),
            with_gate_sum_s=both.with_gate_s.sum(), with_gate_both_modes_sum_s=both.with_gate_both_modes_s.sum(),
            saved_best7=1 - both.best7_s.sum() / both.mf_s.sum() if len(both) else np.nan,
            saved_with_gate=1 - both.with_gate_s.sum() / both.mf_s.sum() if len(both) else np.nan,
            gate_over_best7_median=x.gate_over_best7.median(), gate_over_mf_median=x.gate_over_mf.median(),
            dense_over_hyper_median=x.dense_over_hyper.median()))
    return pd.DataFrame(rows)


def strategies(d: pd.DataFrame) -> pd.DataFrame:
    """`strategies_of` for the whole reference set and for each bin of qubits."""
    ref = d[(d.group == "candidates, large steps") & d.mf_s.notna()]
    bins = pd.cut(ref.qubits, QUBIT_BINS, labels=QUBIT_LABELS)
    out = [strategies_of(ref, "all", with_reference_session=True)]
    out += [strategies_of(x, f"{name} qubits") for name, x in ref.groupby(bins, observed=True)]
    return pd.concat(out, ignore_index=True)


def strategies_of(ref: pd.DataFrame, cut: str, with_reference_session: bool = False) -> pd.DataFrame:
    """The strategies on the networks `ref` with the gate-order plan added, from this session's block times.
    The seven's planning seconds are the reference analysis's (Girvan-Newman limit 30 s); gate order's is
    measured. `best7` is the best of seven, `best7_gate` the best of eight."""
    ref = ref.set_index("circuit")
    ct = pd.read_csv(R / "bl_res_circuits.csv")
    ct = ct[(ct.gn_limit_s == 30.0) & ct.circuit.isin(ref.index)]
    seven = ct[ct.strategy == "best7"].set_index("circuit")
    gate = ref.gate_hyper_s
    defs = {
        "minfill": (ref.mf_s, ref.mf_planning_s),
        "best7": (ref.best7_s, seven.planning_s.reindex(ref.index)),
        "gate_order": (gate, ref.gate_planning_s),
        "mf_gate": (np.fmin(ref.mf_s, gate), ref.mf_planning_s + ref.gate_planning_s),
        "best7_gate": (np.fmin(ref.best7_s, gate), seven.planning_s.reindex(ref.index) + ref.gate_planning_s),
    }
    # without timing anything: the plan the cost model predicts faster, of MinFill's and the gate-order plan
    pl = pd.read_csv(R / "bl_res_plans.csv")
    mf_pred = pl[pl.generator == "mf"].set_index("circuit").pred_a_s_plan.reindex(ref.index)
    pick_gate = (ref.gate_hyper_pred_a_s < mf_pred) & gate.notna()
    defs["mf_gate_model"] = (pd.Series(np.where(pick_gate, gate, ref.mf_s), index=ref.index),
                             ref.mf_planning_s + ref.gate_planning_s)
    rows = []
    for name, (time, planning) in defs.items():
        ok = time.notna()
        t, pln, mf = time[ok], planning[ok], ref.mf_s[ok]
        saving, over = mf - t, pln - ref.mf_planning_s[ok]
        n = np.where((saving > 0) & (over > 0), over / saving, np.where((over <= 0) & (saving >= 0), 0.0, np.inf))
        if name == "gate_order":  # no MinFill run at all: the planning is cheaper than MinFill's
            n = np.where(saving > 0, 0.0, np.inf)
        fin = n[np.isfinite(n)]
        share = saving / mf
        rows.append(dict(label=LABEL, session="g1", cut=cut, strategy=name, circuits=int(ok.sum()), t_mf_sum=mf.sum(),
                         time_sum=t.sum(), saving_share_sum=1 - t.sum() / mf.sum(), saving_share_median=share.median(),
                         faster_than_mf=int((share > RESOLVED).sum()), slower_than_mf=int((share < -RESOLVED).sum()),
                         planning_sum=pln.sum(), planning_median=pln.median(),
                         breakeven_set=(over.sum() / saving.sum()) if saving.sum() > 0 and over.sum() > 0 else
                         (0.0 if saving.sum() > 0 else np.inf),
                         breakeven_median=float(np.median(n)), pays_within_1=int((fin <= 1).sum()),
                         pays_within_10=int((fin <= 10).sum()), pays_within_30=int((fin <= 30).sum()),
                         never=int((~np.isfinite(n)).sum())))
    out = pd.DataFrame(rows)
    if not with_reference_session:
        return out
    old = pd.read_csv(R / "bl_res_strategies.csv")
    old = old[(old.group == "candidates, large steps") & (old.gn_limit_s == 30.0)
              & old.strategy.isin(["minfill", "best7", "best7_1s", "model7", "mf_fc1"])]
    old = old.assign(label="reference session (the seven generators)", session="s1", cut="all")
    return pd.concat([out, old[[c for c in out.columns if c in old]]], ignore_index=True)


def model(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode in ("hyper", "dense"):
        k = f"gate_{mode}"
        x = d[d[f"{k}_s"].notna()].assign(qubit_bin=lambda y: pd.cut(y.qubits, QUBIT_BINS, labels=QUBIT_LABELS))
        for name, y in list(x.groupby("qubit_bin", observed=True)) + [("all", x)]:
            ea, eh = y[f"{k}_pred_a_s"] / y[f"{k}_s"] - 1, y[f"{k}_pred_here_s"] / y[f"{k}_s"] - 1
            wide = y[f"{k}_top_terms"].fillna("").str.contains("el_wide")
            rows.append(dict(label=LABEL, mode=mode, qubits=str(name), plans=len(y), measured_s_min=y[f"{k}_s"].min(),
                             measured_s_max=y[f"{k}_s"].max(), stored_median=ea.median(), stored_min=ea.min(),
                             stored_max=ea.max(), session_median=eh.median(), session_min=eh.min(), session_max=eh.max(),
                             slow_kernel_in_top_terms=int(wide.sum()),
                             beyond_grid_share_median=y[f"{k}_beyond_grid_share"].median(),
                             example_top_terms=y[f"{k}_top_terms"].iloc[len(y) // 2] if len(y) else ""))
    return pd.DataFrame(rows)


def memory(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode in ("hyper", "dense"):
        k = f"gate_{mode}"
        x = d[d[f"{k}_status"].isin(["ok", "oom"])]
        for q, y in x.groupby("qubits"):
            rows.append(dict(label=LABEL, mode=mode, qubits=q, plans=len(y), ran=int((y[f"{k}_status"] == "ok").sum()),
                             out_of_memory=int((y[f"{k}_status"] == "oom").sum()),
                             log2_largest_tensor=y[f"{k}_log2_max_el"].max(), executor_count_gb=y[f"{k}_peak_gb"].max(),
                             count_with_copies_gb=y[f"{k}_peak_copy_gb"].max(), five_state_vectors_gb=5 * 2.0**q * 8 / 2**30,
                             three_state_vectors_gb=3 * 2.0**q * 8 / 2**30))
    return pd.DataFrame(rows)


def pilot() -> pd.DataFrame:
    """The pilot's timings (session p1: 2 CPUs on a node with a load of 38) next to the full run's (g1)."""
    t = pd.read_csv(R / "bl_gate_order_timings.csv")
    t = t[t.status == "ok"]
    a = t[t.session == "p1"].set_index(["circuit", "what", "mode"])
    b = t[t.session == "g1"].set_index(["circuit", "what", "mode"])
    j = a[["mean", "n", "node"]].join(b[["mean", "n", "node"]], lsuffix="_pilot", rsuffix="_full", how="left")
    j["pilot_over_full"] = j.mean_pilot / j.mean_full
    return j.reset_index().assign(label=LABEL)


def main(a=None) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    d = per_network()
    d.to_csv(R / "bl_res_gate_order.csv", index=False)
    show = ["circuit", "group", "qubits", "tensors", "mf_s", "best7_generator", "best7_s", "gate_hyper_s", "gate_dense_s",
            "gate_over_best7", "fastest", "gate_hyper_amplitude_diff"]
    print(d[show].round(4).to_string())
    s = summary(d)
    s.to_csv(R / "bl_res_gate_order_summary.csv", index=False)
    print(s.drop(columns="label").round(3).to_string())
    st = strategies(d)
    st.to_csv(R / "bl_res_gate_order_strategies.csv", index=False)
    print(st.round(3).to_string())
    pi = pilot()
    pi.to_csv(R / "bl_res_gate_order_pilot.csv", index=False)
    print(pi.drop(columns="label").round(4).to_string())
    m = model(d)
    m.to_csv(R / "bl_res_gate_order_model.csv", index=False)
    print(m.drop(columns=["label", "example_top_terms"]).round(3).to_string())
    mem = memory(d)
    mem.to_csv(R / "bl_res_gate_order_memory.csv", index=False)
    print(mem.drop(columns="label").round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
