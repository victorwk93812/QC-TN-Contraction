"""fig_beyond.py — builders for the "beyond the paper" section (deck slides after the reproduction section).

Two results, both read from the repository's committed result files, never from results/raw/ and never typed:
  the whole process against plain MinFill   results/fp_*.csv   (experiments/fp_full_process.py),
                                            notes src/notes/ext-full-process.md
  a calibrated cost function                results/cm_*.csv, results/cm_cal_v100_a.json
                                            (experiments/cm_eval.py, python -m qctn.cost),
                                            notes src/notes/ext-cost-model.md
Every text is formatted from the unrounded value. Where a trace derives a number that the notes don't state in
the same form, its docstring gives the definition. Registered into figures.BUILDERS.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from decimal import ROUND_HALF_UP, Decimal

from .fig_repro import RESULTS, _f2, _rows, _span

MODE_NAMES = {"dense": "dense", "hyper": "hyperindex"}
GEN_NAMES = {"mf": "MinFill", "minfill_mrs": "MinFill-MRS", "minfillbg_mrs": "MinFill-BG (MRS)",
             "gn": "Girvan–Newman", "fc": "FlowCutter", "jdrasil": "Jdrasil", "tamaki": "Tamaki"}


def _fig():
    from . import figures
    return figures


def _pct(v, nd=1) -> str:
    """A fraction as a percentage with nd decimals and a typographic minus."""
    s = f"{100 * float(v):.{nd}f}"
    return s.replace("-", "−")


def _dec(s: str, nd: int) -> str:
    """Round a decimal string from a CSV half up (0.415 → 0.42, as the notes do), not through a binary float."""
    return str(Decimal(s).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _hyper(name, **where):
    """Rows of a full-process table in hyperindex mode (the primary mode) that match `where`."""
    return [r for r in _rows(name) if r["mode"] == "hyper" and all(r[k] == v for k, v in where.items())]


def _one(rows):
    if len(rows) != 1:
        raise ValueError(f"expected one row, got {len(rows)}")
    return rows[0]


# ---- the whole process against plain MinFill --------------------------------------------------------------------

def X1():
    """What the pipeline costs before the first contraction, and what the best plan saves per contraction.

    Planning: fp_overheads.csv, seconds per circuit over the 224 hyperindex circuits (our generators on the
    login node, 10 s limits). One contraction: fp_picks.csv, the MinFill plan's mean GPU time per circuit
    (`t_mf`), median over circuits. Saving: fp_summary.csv, strategy `oracle` (the fastest of a circuit's
    candidates), per contraction. `select_ms_txt` is 7 × the median feature time + one model call.
    `contractions_per_planning_txt` is the median planning time of all seven over the median MinFill
    contraction, to the nearest ten."""
    ov = {r["item"]: r for r in _rows("fp_overheads.csv")}
    gens = []
    for key, name in GEN_NAMES.items():
        r = ov[f"generator {key}"]
        gens.append({"key": key, "name": name, "median_s": float(r["median_s"]), "median_txt": _dec(r["median_s"], 2),
                     "p90_txt": _dec(r["p90_s"], 1), "max_txt": _dec(r["max_s"], 0)})
    gens.sort(key=lambda g: g["median_s"])
    seq, par = ov["all generators, one after another"], ov["all generators, side by side"]
    select_s = 7 * float(ov["features of one plan"]["median_s"]) + float(ov["model call, 7 plans"]["median_s"])
    t_mf = [float(r["t_mf"]) for r in _hyper("fp_picks.csv", strategy="minfill")]
    t_med = statistics.median(t_mf)
    orc = _one(_hyper("fp_summary.csv", limit_s="10", strategy="oracle", group_by="all", group="all"))
    plans = _hyper("fp_plans.csv")
    per_circuit = {}
    for r in plans:
        per_circuit[r["circuit"]] = per_circuit.get(r["circuit"], 0) + 1
    return _fig().write_doc("X1", "chart", {"title": "The whole process: fixed costs against one contraction",
                                            "source": "results/fp_overheads.csv, fp_picks.csv, fp_summary.csv, fp_plans.csv; src/notes/ext-full-process.md"}, {
        "generators": gens, "limit_s": int(orc["limit_s"]),
        "at_limit": [g["name"] for g in gens if g["median_s"] >= int(orc["limit_s"])],
        "circuits": len(t_mf), "plans": len(plans), "all_seven_circuits": sum(n == 7 for n in per_circuit.values()),
        "seq": {"median_s": float(seq["median_s"]), "median_txt": f"{float(seq['median_s']):.1f}",
                "mean_txt": f"{float(seq['mean_s']):.1f}", "p90_txt": f"{float(seq['p90_s']):.0f}"},
        "par": {"median_s": float(par["median_s"]), "median_txt": f"{float(par['median_s']):.1f}"},
        "select_ms_txt": f"{1e3 * select_s:.0f}",
        "t_mf": {"median_s": round(t_med, 6), "median_txt": f"{t_med:.3f}", "sum_txt": f"{sum(t_mf):.1f}"},
        "contractions_per_planning_txt": f"{round(float(seq['median_s']) / t_med, -1):.0f}",
        "oracle": {"saving_median_s": float(orc["saving_median_s"]),
                   "saving_median_ms_txt": f"{1e3 * float(orc['saving_median_s']):.1f}",
                   "saving_p90_ms_txt": f"{1e3 * float(orc['saving_p90_s']):.0f}",
                   "saving_max_ms_txt": f"{1e3 * float(orc['saving_max_s']):.0f}",
                   "saving_mean_ms_txt": f"{1e3 * float(orc['saving_mean_s']):.0f}",
                   "rel_median_pct_txt": _pct(orc["saving_rel_median"]),
                   "total_pct_txt": _pct(orc["saving_total_rel"]),
                   "within_noise_pct_txt": _pct(1 - float(orc["clear_0.04"]), 0)},
    })


BREAKEVEN = [  # (group, strategy in fp_breakeven.csv, label on the slide)
    ("seven", "oracle", "best of seven, perfect pick"),
    ("seven", "ranker_ours_ndcg", "a ranker trained on our timings"),
    ("seven", "flops", "fewest flops"),
    ("seven", "ranker_release_pair", "the release's opt_pair model"),
    ("seven", "ranker_release_ndcg", "the release's opt_ndcg model"),
    ("pair", "pair_minfill_mrs_oracle", "MinFill + MinFill-MRS"),
    ("pair", "pair_minfillbg_mrs_oracle", "MinFill + MinFill-BG (MRS)"),
    ("pair", "pair_gn_oracle", "MinFill + Girvan–Newman"),
]
BREAKEVEN_GROUPS = {"seven": "All seven generators, then pick one plan",
                    "pair": "MinFill plus one fast generator, perfect pick of the two"}
SMALL_N = 10      # "within a few repeats": no seven-generator strategy breaks even on any circuit by then
LARGE_N = 1000    # the share of circuits that break even by then (column share_n1000)


def X2():
    """Break-even repeats N*: from which number of contractions of the same network a strategy stays ahead of
    contracting the MinFill plan directly (fp_breakeven.csv; measured planning times, 10 s limits, generators one
    after another). `nstar_total` is for the benchmark as one job: summed overhead / summed saving over the 224
    circuits. `within_small` counts circuits whose own N* is at most SMALL_N under any of the seven-generator
    strategies shown (fp_picks.csv). `whatif` is the range of the oracle's benchmark N* over the other planning
    scenarios of the file (1 s and 0.1 s limits, planning side by side): modelled, not measured."""
    bk = {r["strategy"]: r for r in _hyper("fp_breakeven.csv", limit_s="10", run="seq")}
    rows = []
    for group, key, label in BREAKEVEN:
        r = bk[key]
        rows.append({"group": group, "key": key, "label": label, "nstar_total": float(r["nstar_total"]),
                     "nstar_txt": f"{float(r['nstar_total']):,.0f}",
                     "overhead_median_txt": f"{float(r['overhead_median_s']):.1f}",
                     "share_large_pct_txt": _pct(r[f"share_n{LARGE_N}"], 0), "never_pct_txt": _pct(r["never"], 0)})
    by = {r["key"]: r for r in rows}
    seven = [k for g, k, _ in BREAKEVEN if g == "seven"]
    picks = [r for r in _hyper("fp_picks.csv") if r["strategy"] in seven]
    orc = [r for r in picks if r["strategy"] == "oracle"]
    quick = min(orc, key=lambda r: float(r["nstar_seq"]))
    other = [float(r["nstar_total"]) for r in _hyper("fp_breakeven.csv", strategy="oracle")
             if (r["limit_s"], r["run"]) != ("10", "seq")]
    other_ov = [float(r["overhead_median_s"]) for r in _hyper("fp_breakeven.csv", strategy="oracle")
                if (r["limit_s"], r["run"]) != ("10", "seq")]
    rel = [by[k]["nstar_total"] for k in seven if k.startswith("ranker_release")]
    pair_ov = [float(bk[k]["overhead_median_s"]) for g, k, _ in BREAKEVEN if g == "pair"]
    o = bk["oracle"]
    return _fig().write_doc("X2", "chart", {"title": "Break-even repeats against plain MinFill",
                                            "source": "results/fp_breakeven.csv, fp_picks.csv; src/notes/ext-full-process.md"}, {
        "rows": rows, "by_key": by, "groups": BREAKEVEN_GROUPS, "circuits": int(o["circuits"]),
        "release_txt": f"{min(rel):,.0f}–{max(rel):,.0f}",
        "pair_overhead_txt": f"{min(pair_ov):.1f}–{max(pair_ov):.0f}",
        "large_n": LARGE_N, "small_n": SMALL_N, "within_small": sum(float(r["nstar_seq"]) <= SMALL_N for r in picks),
        "quickest": {"circuit": quick["circuit"], "nstar_txt": f"{float(quick['nstar_seq']):.0f}",
                     "t_mf_txt": f"{float(quick['t_mf']):.2f}", "t_best_txt": f"{float(quick['t_pick']):.2f}"},
        "oracle": {"overhead_median_txt": f"{float(o['overhead_median_s']):.0f}",
                   "nstar_median_txt": f"{float(o['nstar_median']):,.0f}",
                   "time_ratio_n1_txt": f"{float(o['time_ratio_n1']):.0f}",
                   "time_ratio_n100_txt": f"{float(o['time_ratio_n100']):.1f}",
                   "time_ratio_n1000_txt": f"{float(o['time_ratio_n1000']):.2f}"},
        "ranker": {"nstar_median_txt": f"{float(bk['ranker_ours_ndcg']['nstar_median']):,.0f}"},
        "whatif": {"scenarios": len(other), "nstar_txt": f"{min(other):.0f}–{max(other):.0f}",
                   "overhead_txt": f"{min(other_ov):.0f}–{max(other_ov):.0f}"},
    })


def _bin_txt(label: str) -> str:
    """'<2^30' → '< 2^30', '2^30-33' → '2^30–2^33', '>2^39' → '> 2^39' (the bin labels of fp_size.csv, spelled out).
    The slide typesets the exponents from the bin's `lo` and `hi`."""
    m = re.fullmatch(r"([<>]?)2\^(\d+)(?:-(\d+))?", label)
    if m.group(3):
        return f"2^{m.group(2)}–2^{m.group(3)}"
    return f"{m.group(1)} 2^{m.group(2)}"


def X3():
    """How the best plan's saving grows with the size of the circuit's MinFill plan.

    Points: one per circuit, x = log2 flops of the MinFill plan in hyperindex form (fp_plans.csv), y = the
    oracle's relative saving 1 − t_best / t_mf (fp_picks.csv). Bins: fp_size.csv, binning `log2_flops_mf`.
    Noise: fp_noise.csv, the best-of-seven saving expected if all seven plans were equally fast; the two
    thresholds are the ones fp_summary.csv tabulates (columns clear_0.02, clear_0.04)."""
    flops = {r["circuit"]: float(r["log2_flops"]) for r in _hyper("fp_plans.csv", generator="mf")}
    pts = sorted((round(flops[r["circuit"]], 2), round(float(r["saving_rel"]), 4))
                 for r in _hyper("fp_picks.csv", strategy="oracle"))
    bins = []
    for r in _hyper("fp_size.csv", binning="log2_flops_mf"):
        e = [int(x) for x in re.findall(r"\d+", r["bin"].replace("2^", "", 1))]
        bins.append({"bin": r["bin"], "label": _bin_txt(r["bin"]), "lo": None if r["bin"].startswith("<") else e[0],
                     "hi": None if r["bin"].startswith(">") else e[-1], "circuits": int(r["circuits"]),
                     "rel_median": float(r["saving_rel_median"]), "rel_median_txt": _pct(r["saving_rel_median"]),
                     "saving_median_ms_txt": f"{1e3 * float(r['saving_median_s']):.0f}",
                     "t_mf_median_txt": f"{float(r['t_mf_median_s']):.2f}",
                     "nstar_median_txt": f"{float(r['nstar_seq_median']):,.0f}",
                     "clear_pct_txt": _pct(r["clear_0_04"], 0)})
    bins.sort(key=lambda b: -1 if b["lo"] is None else b["lo"])
    noise = {r["item"]: float(r["value"]) for r in _hyper("fp_noise.csv")}
    header = _rows("fp_summary.csv")[0].keys()
    thresholds = sorted(float(c.split("_")[1]) for c in header if re.fullmatch(r"clear_0\.\d+", c))
    trend = {r["x"]: r for r in _hyper("fp_size_trend.csv")}
    share = {r["bin"]: int(r["circuits"]) for r in _hyper("fp_size.csv", binning="arithmetic_share")}
    big = [b for b in bins if b["rel_median"] > 0.5]
    return _fig().write_doc("X3", "chart", {"title": "The saving against the size of the MinFill plan",
                                            "source": "results/fp_plans.csv, fp_picks.csv, fp_size.csv, fp_size_trend.csv, fp_noise.csv; src/notes/ext-full-process.md"}, {
        "points": [list(p) for p in pts], "circuits": len(pts), "bins": bins,
        "noise": {"equal_plans_pct_txt": _pct(noise["apparent best-of-7 saving if all plans were equal"]),
                  "floor": thresholds[0], "floor_pct_txt": _pct(thresholds[0], 0),
                  "unclear": thresholds[1], "unclear_pct_txt": _pct(thresholds[1], 0)},
        "spearman": {"flops_txt": _f2(trend["log2_flops"]["spearman_saving_rel"]),
                     "tensors_txt": _f2(trend["tensors"]["spearman_saving_rel"])},
        "big": {"from_log2": min(b["lo"] for b in big),
                "circuits": sum(b["circuits"] for b in big),
                "rel_txt": f"{_pct(min(b['rel_median'] for b in big), 0)}–{_pct(max(b['rel_median'] for b in big), 0)}"},
        "arith_over_10_circuits": share["10-50%"] + share[">50%"],
        "largest_log2_txt": f"{max(flops.values()):.1f}",
    })


# ---- a calibrated cost function ---------------------------------------------------------------------------------

TOY_H = [3, 3, 3, 3, 3, 3]   # host time of each step (illustration, arbitrary units)
TOY_W = [2, 2, 8, 7, 2, 2]   # device time of each step


def pipeline(h, w):
    """The cost model's two-stage recursion (src/notes/ext-cost-model.md, "A plan's time"): the host issues step k
    at H_k = h_1 + … + h_k; the device finishes it at F_k = max(F_{k−1}, H_k) + w_k. Returns one record per step."""
    out, H, F = [], 0, 0
    for k, (hk, wk) in enumerate(zip(h, w), 1):
        H0, H = H, H + hk
        start = max(F, H)
        F = start + wk
        out.append({"k": k, "h": hk, "w": wk, "host": [H0, H], "device": [start, F], "waits": start > H})
    return out


def _median_by_mode(rows, f):
    return {m: statistics.median(f(r) for r in rows if r["mode"] == m) for m in MODE_NAMES}


def X4():
    """The cost model: how a plan's seconds are assembled, and what the calibration costs.

    `toy`: the recursion on six illustrative steps (TOY_H, TOY_W), not a measurement. `calibration`:
    cm_calibrations.csv (seconds on the V100, steps timed) and the difference in predicted plan time between the
    quick and the full calibration on the same-session plans (`vs_a_median_abs`). `terms`: priced terms of the
    V100 calibration (cm_terms.csv). `additive`: per mode, the median over the same-session plans of
    cm_add / cm − 1 (cm_predictions.csv): how far the plain sum of the model's own step times lies above its
    pipeline prediction. This compares two predictions; the measured comparison is in the notes only."""
    steps = pipeline(TOY_H, TOY_W)
    cal = {(r["calibration"], r["set"], r["mode"]): r for r in _rows("cm_calibrations.csv")}
    full, quick = cal[("v100_a", "v100_same", "dense")], cal[("v100_a_quick", "v100_same", "dense")]
    vs = [float(cal[("v100_a_quick", "v100_same", m)]["vs_a_median_abs"]) for m in MODE_NAMES]
    same = [r for r in _rows("cm_predictions.csv") if r["set"] == "v100_same"]
    add = _median_by_mode(same, lambda r: float(r["cm_add"]) / float(r["cm"]) - 1)
    env = json.loads((RESULTS / "cm_cal_v100_a.json").read_text())["environment"]
    return _fig().write_doc("X4", "chart", {"title": "A plan's time: host issues, device computes",
                                            "source": "results/cm_calibrations.csv, cm_terms.csv, cm_predictions.csv, cm_cal_v100_a.json; src/notes/ext-cost-model.md"}, {
        "toy": {"steps": steps, "host_end": steps[-1]["host"][1], "pipeline": steps[-1]["device"][1],
                "additive": sum(TOY_H) + sum(TOY_W)},
        "calibration": {"seconds_txt": f"{float(full['seconds']):.0f}", "steps": int(full["grid_ok"]),
                        "quick_seconds_txt": f"{float(quick['seconds']):.0f}", "quick_steps": int(quick["grid_ok"]),
                        "quick_vs_full_pct_txt": f"{_pct(min(vs))}–{_pct(max(vs))}",
                        "node": env["node"], "date": env["date"][:10]},
        "terms": sum(r["calibration"] == "v100_a" for r in _rows("cm_terms.csv")),
        "additive": {m: {"pct_txt": _pct(v, 0)} for m, v in add.items()},
        "env": {"device": env["device"], "cupy": env["cupy"], "numpy": env["numpy"], "cpu": "Intel Xeon E5-2698 v4"},
    })


def _acc(rows, s, mode, predictor="cm"):
    return _one([r for r in rows if (r["set"], r["mode"], r["group_by"], r["predictor"]) == (s, mode, "all", predictor)])


def X5():
    """Predicted against measured seconds per plan (cm_predictions.csv, set `v100_same`: timed right after the
    calibration, same job, same GPU), and the error summaries of cm_accuracy.csv: |predicted / measured − 1|.
    `full`: the same calibration against the Phase 4 full run of a month earlier; `scaled` is that error with one
    factor per node and mode (fitted on the timings: it locates the error, it isn't a prediction). `node_ratios`:
    measured / predicted per node of the full run (cm_nodes.csv)."""
    preds = [r for r in _rows("cm_predictions.csv") if r["set"] == "v100_same"]
    acc = _rows("cm_accuracy.csv")
    panels = {}
    for m, name in MODE_NAMES.items():
        a = _acc(acc, "v100_same", m)
        f = _acc(acc, "v100_full", m)
        sc = _acc(acc, "v100_full", m, "cm_scaled")
        panels[m] = {"name": name, "plans": int(a["plans"]),
                     "points": sorted([float(f"{float(r['mean']):.4g}"), float(f"{float(r['cm']):.4g}")] for r in preds if r["mode"] == m),
                     "median_txt": _pct(a["median_abs_rel"]), "bias_txt": _pct(a["bias_median"]), "p90_txt": _pct(a["p90_abs_rel"]),
                     "within_10_txt": _pct(a["within_10"], 0),
                     "full": {"plans": int(f["plans"]), "median_txt": _pct(f["median_abs_rel"]), "bias_txt": _pct(f["bias_median"]),
                              "scaled_txt": _pct(sc["median_abs_rel"])}}
    nodes = [{"node": r["node"], "mode": r["mode"], "ratio": float(r["median"]), "ratio_txt": _f2(r["median"])}
             for r in _rows("cm_nodes.csv")]
    slow = max(nodes, key=lambda n: n["ratio"])["node"]
    rest = [n["ratio"] for n in nodes if n["node"] != slow]
    odd = [n["ratio"] for n in nodes if n["node"] == slow]
    allr = rest + odd
    lo = min(v for p in panels.values() for pt in p["points"] for v in pt)
    hi = max(v for p in panels.values() for pt in p["points"] for v in pt)
    return _fig().write_doc("X5", "chart", {"title": "Predicted against measured seconds",
                                            "source": "results/cm_predictions.csv, cm_accuracy.csv, cm_nodes.csv; src/notes/ext-cost-model.md"}, {
        "panels": panels, "within_pct": 10, "axis": {"lo": 10 ** math.floor(math.log10(lo)), "hi": 10 ** math.ceil(math.log10(hi))},
        "node_ratios": nodes, "slow_node": slow, "rest_nodes": sorted({n["node"] for n in nodes if n["node"] != slow}),
        "rest_txt": _span(min(rest), max(rest)), "slow_txt": _span(min(odd), max(odd)),
        "slower_pct_txt": f"{_pct(min(allr) - 1, 0)}–{_pct(max(allr) - 1, 0)}",
    })


def _rank(rows, s, mode, predictor):
    r = _one([r for r in rows if (r["set"], r["mode"], r["group_by"], r["predictor"]) == (s, mode, "all", predictor)])
    return {"spearman": float(r["spearman_median"]), "spearman_txt": _f2(r["spearman_median"]),
            "best_txt": _pct(r["same_best"], 0), "regret_txt": _pct(r["regret_rel_mean"]),
            "regret_s_txt": f"{float(r['regret_s_sum']):.2f}", "circuits": int(r["circuits"]),
            "spread_txt": _pct(float(r["spread_median"]) - 1, 0)}


def X6():
    """Ranking a circuit's plans, the cost model (`cm`) against the flop count (`flops`), and the model's limits.

    `ranking`: cm_ranking_summary.csv, circuits with at least 3 timed plans: median within-circuit Spearman of
    predicted with measured time, share of circuits where the predicted best plan is the measured best, mean
    regret (time of the plan picked / time of the best − 1). `ceiling`: the full run's repeats split in halves and
    ranked against each other (cm_split_half.csv). `transfer`: the other machine's calibration (cm_accuracy.csv,
    predictor `cm_other`, median of predicted / measured − 1): a factor too long is 1 + bias, too short 1 / (1 + bias).
    `slow_kernel`: on the V100 calibration (cm_terms.csv), the device price per element of a copy or an
    element-wise product in the slow mode (`*_wide`, per element and merged axis, at 18 and at 20 axes) over the
    plain per-element price; min and max of the four ratios."""
    rk = _rows("cm_ranking_summary.csv")
    ranking = {s: {m: {"name": MODE_NAMES[m], "model": _rank(rk, s, m, "cm"), "flops": _rank(rk, s, m, "flops")}
                   for m in MODE_NAMES} for s in ("v100_full", "v100_same")}
    half = [r for r in _rows("cm_split_half.csv") if r["set"] == "v100_full"]
    ceiling = {m: {"best_txt": _pct(statistics.mean(r["same_best"] == "True" for r in half if r["mode"] == m), 0),
                   "spearman_txt": _f2(statistics.median(float(r["spearman"]) for r in half if r["mode"] == m))}
               for m in MODE_NAMES}
    acc = _rows("cm_accuracy.csv")
    long_ = [1 + float(_acc(acc, "cpu8_same", m, "cm_other")["bias_median"]) for m in MODE_NAMES]
    short = [1 / (1 + float(_acc(acc, s, m, "cm_other")["bias_median"])) for s in ("v100_same", "v100_full") for m in MODE_NAMES]
    cpu = {m: _acc(acc, "cpu8_same", m) for m in MODE_NAMES}
    price = {r["term"]: float(r["device_s"]) for r in _rows("cm_terms.csv") if r["calibration"] == "v100_a"}
    axes = [18, 20]
    ratios = [price[f"{t}:el_wide"] * d / price[f"{t}:el"] for t in ("copy", "mul") for d in axes]
    env = json.loads((RESULTS / "cm_cal_v100_a.json").read_text())["environment"]
    return _fig().write_doc("X6", "table", {"title": "Ranking plans: the cost model against flops; limits",
                                            "source": "results/cm_ranking_summary.csv, cm_split_half.csv, cm_accuracy.csv, cm_terms.csv, cm_cal_v100_a.json; src/notes/ext-cost-model.md"}, {
        "ranking": ranking, "ceiling": ceiling,
        "transfer": {"short_txt": f"{min(short):.0f}–{max(short):.0f}", "long_txt": " and ".join(f"{v:.0f}" for v in sorted(long_)),
                     "all_txt": f"{min(short + long_):.0f}–{max(short + long_):.0f}"},
        "cpu": {m: {"median_txt": _pct(cpu[m]["median_abs_rel"]), "bias_txt": _pct(cpu[m]["bias_median"]),
                    "plans": int(cpu[m]["plans"])} for m in MODE_NAMES},
        "slow_kernel": {"axes": axes, "ratio_txt": f"{min(ratios):.0f}–{max(ratios):.0f}",
                        "cupy": env["cupy"], "device": env["device"].replace("Tesla ", "").split("-")[0]},
    })


BUILDERS = {f.__name__: f for f in [X1, X2, X3, X4, X5, X6]}
