"""fig_beyond.py — builders for the "beyond the paper" section (deck slides after the reproduction section).

Four results, all read from the repository's committed result files, never from results/raw/ and never typed:
  X1–X3    the whole process against plain MinFill   results/fp_*.csv   (experiments/fp_full_process.py),
                                                     notes src/notes/ext-full-process.md
  X4–X6    a calibrated cost function                results/cm_*.csv, results/cm_cal_v100_a.json
                                                     (experiments/cm_eval.py, python -m qctn.cost),
                                                     notes src/notes/ext-cost-model.md
  X7–X9    an open benchmark                         results/bench_*.csv (experiments/bench_*.py),
                                                     notes src/notes/ext-benchmark.md
  X10–X12  learning on the cost function, and        results/rr_*.csv (experiments/rr_*.py),
           which generators to run                   notes src/notes/ext-residual-ranker.md
Every text is formatted from the unrounded value. Where a trace derives a number that the notes don't state in
the same form, its docstring gives the definition. Registered into figures.BUILDERS.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import re
import statistics
from collections import Counter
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
    scenarios of the file (1 s and 0.1 s limits, planning side by side): modelled, not measured. `measured` is what
    the open benchmark then measured on our own plans (bench_limits_best.csv: best of seven on its 229 circuits,
    generators one after another, the anytime solvers at 10 s and at 1 s), next to the modelled N* for 1 s limits
    one after another (`assumed_1s_txt`, the same scenario)."""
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
    assumed = _one(_hyper("fp_breakeven.csv", strategy="oracle", limit_s="1", run="seq"))
    best = {float(r["anytime_limit"]): r for r in _rows("bench_limits_best.csv")}
    return _fig().write_doc("X2", "chart", {"title": "Break-even repeats against plain MinFill",
                                            "source": "results/fp_breakeven.csv, fp_picks.csv, bench_limits_best.csv; src/notes/ext-full-process.md, ext-benchmark.md"}, {
        "measured": {"circuits": int(best[10.0]["circuits"]),
                     "nstar_10s_txt": f"{float(best[10.0]['break_even_repeats']):.0f}",
                     "nstar_1s_txt": f"{float(best[1.0]['break_even_repeats']):.0f}",
                     "saving_10s_pct_txt": f"{float(best[10.0]['saving_pct']):.1f}",
                     "saving_1s_pct_txt": f"{float(best[1.0]['saving_pct']):.1f}",
                     "assumed_1s_txt": f"{float(assumed['nstar_total']):.0f}"},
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


def X4():
    """The cost model: how a plan's seconds are assembled, and what the calibration costs.

    `toy`: the recursion on six illustrative steps (TOY_H, TOY_W), not a measurement. `calibration`:
    cm_calibrations.csv (seconds on the V100, steps timed) and the difference in predicted plan time between the
    quick and the full calibration on the same-session plans (`vs_a_median_abs`). `terms`: priced terms of the
    V100 calibration (cm_terms.csv). `measured`: cm_pipeline.csv, rows with the median of the profile's passes
    per step: on plans timed step by step (a synchronisation after every step) and end to end, the recursion
    applied to the measured host and device times, and the plain sum of the synchronised step times, each over
    the measured end-to-end time, median over plans, as a percentage above it."""
    steps = pipeline(TOY_H, TOY_W)
    cal = {(r["calibration"], r["set"], r["mode"]): r for r in _rows("cm_calibrations.csv")}
    full, quick = cal[("v100_a", "v100_same", "dense")], cal[("v100_a_quick", "v100_same", "dense")]
    vs = [float(cal[("v100_a_quick", "v100_same", m)]["vs_a_median_abs"]) for m in MODE_NAMES]
    prof = {r["mode"]: r for r in _rows("cm_pipeline.csv") if r["step_statistic"] == "median"}
    env = json.loads((RESULTS / "cm_cal_v100_a.json").read_text())["environment"]
    return _fig().write_doc("X4", "chart", {"title": "A plan's time: host issues, device computes",
                                            "source": "results/cm_calibrations.csv, cm_terms.csv, cm_pipeline.csv, cm_cal_v100_a.json; src/notes/ext-cost-model.md"}, {
        "toy": {"steps": steps, "host_end": steps[-1]["host"][1], "pipeline": steps[-1]["device"][1],
                "additive": sum(TOY_H) + sum(TOY_W)},
        "calibration": {"seconds_txt": f"{float(full['seconds']):.0f}", "steps": int(full["grid_ok"]),
                        "quick_seconds_txt": f"{float(quick['seconds']):.0f}", "quick_steps": int(quick["grid_ok"]),
                        "quick_vs_full_pct_txt": f"{_pct(min(vs))}–{_pct(max(vs))}",
                        "node": env["node"], "date": env["date"][:10]},
        "terms": sum(r["calibration"] == "v100_a" for r in _rows("cm_terms.csv")),
        "measured": {m: {"plans": int(prof[m]["plans"]), "circuits": int(prof[m]["circuits"]),
                         "pipeline_pct_txt": _pct(float(prof[m]["pipeline_over_measured_median"]) - 1),
                         "plain_sum_pct_txt": _pct(float(prof[m]["plain_sum_over_measured_median"]) - 1)} for m in MODE_NAMES},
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


# ---- an open benchmark (src/notes/ext-benchmark.md) ---------------------------------------------------------------

def _sig2(v) -> str:
    """A fraction as a percentage with two significant digits (0.0051 → '0.51', 0.027 → '2.7', 0.087 → '8.7')."""
    p = 100 * float(v)
    return f"{p:.2f}" if p < 1 else f"{p:.1f}"


def _quantile(values, q: float) -> float:
    """The q-quantile with linear interpolation between order statistics (as numpy and pandas compute it)."""
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = math.floor(pos)
    return v[lo] + (pos - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo])


def _rows_gz(name):
    with gzip.open(RESULTS / name, "rt", newline="") as f:
        return list(csv.DictReader(f))


def _resolution():
    """What two timings of one plan in one block differ by at the 95th percentile, the MinFill plan's repeated
    timings and the plans timed again under another name pooled (rr_noise_floor.csv; ext-benchmark.md calls it
    the benchmark's resolution)."""
    return float(_one([r for r in _rows("rr_noise_floor.csv") if r["subset"] == "two timings of one plan, same block"])["q95"])


RECORDS = [  # the three record types of dataset format 1 and the fields the slide names (ext-benchmark.md, "Format")
    ("network", "one per tensor network",
     ["hash", "circuit, family", "seed of its random gates", "builder and version", "tensors, qubits, bonds"]),
    ("plan", "one per run of a generator",
     ["network: the network's hash", "generator, version, seed", "time limit", "planning seconds, host class", "hash of the step list"]),
    ("timing", "one per timed run of a plan",
     ["plan: the plan's hash", "every repeat's time", "protocol, backend, versions", "session, position in it", "node, GPU, its state before"]),
]
LINKS = [("plan", "network"), ("timing", "plan")]   # a record names the record it belongs to by that record's hash


def X7():
    """The open benchmark's dataset (results/bench_v1, tables results/bench_*.csv): its three record types, as a
    diagram, and how much of each there is. Plans: bench_generation.csv (one row per plan record; distinct plans
    are distinct step-list hashes). Timings: bench_timings.csv (one row per timing record) and its roles: the
    MinFill plan's second and third timing in a block (`control`) and plans timed again under another generator's
    name (`duplicate`). Sessions: bench_sessions.csv (one row per Slurm task)."""
    gen, circ, tim, ses = (_rows(f"bench_{n}.csv") for n in ("generation", "circuits", "timings", "sessions"))
    roles = Counter(r["role"] for r in tim)
    tens = [int(r["tensors"]) for r in circ]
    second = _one([r for r in _rows("bench_noise.csv") if (r["level"], r["mode"], r["scale"]) == ("sessions", "hyper", "all")])
    best = {float(r["anytime_limit"]): r for r in _rows("bench_limits_best.csv")}
    return _fig().write_doc("X7", "static", {"title": "An open benchmark: three records linked by hashes",
                                             "source": "results/bench_generation.csv, bench_circuits.csv, bench_timings.csv, bench_sessions.csv, bench_noise.csv, bench_limits_best.csv; src/notes/ext-benchmark.md"}, {
        "records": [{"name": n, "per": per, "fields": fields} for n, per, fields in RECORDS],
        "links": [{"from": a, "to": b} for a, b in LINKS],
        "networks": len(circ), "families": len({r["family"] for r in circ}),
        "tensors_txt": f"{min(tens)}–{max(tens):,}", "sample": sum(r["sample"] == "True" for r in circ),
        "plan_records": len(gen), "distinct_plans": len({r["hash"] for r in gen if r["hash"]}), "timings": len(tim),
        "controls": roles["control"], "duplicates": roles["duplicate"],
        "seed": int(float(next(r["seed"] for r in circ if r["seed"]))),
        "tasks": {"reference": sum(r["session"].startswith("s1") for r in ses), "second": sum(r["session"].startswith("s2") for r in ses)},
        "second_circuits": int(second["circuits"]),
        "gpu_hours_txt": f"{sum(float(r['seconds']) for r in ses) / 3600:.1f}",
        "device": ses[0]["device"].replace("Tesla ", ""),
        "mf_circuits": int(best[10.0]["circuits"]),
    })


NOISE_LEVELS = [  # (level in bench_noise.csv, label on the slide)
    ("repeats", "one 50-run mean: its standard error"),
    ("controls", "the MinFill plan, timed three times in a block"),
    ("identical", "the same plan under another generator's name, same block"),
    ("sessions_speedup", "another session, times relative to MinFill"),
    ("sessions", "another session, absolute times"),
]


def X8():
    """Noise: how much two numbers that should be equal differ (bench_noise.csv, hyperindex mode, all time scales;
    |a − b| / mean(a, b) of two 50-run means, for `repeats` the relative standard error of one mean), and what
    that resolves (bench_resolved.csv, the reference session). `vs_release`: our plan against the release's plan of
    the same generator where the step lists are identical, hyperindex, not RQC, not MinFill
    (bench_vs_release.csv): `rel_ratio` is the two runs' times relative to their own MinFill time, `ratio` the
    absolute times. `slow_node_pct_txt`: the same identical plans (MinFill's included) by the node the full run
    timed them on (p4full_timing.csv), median of full run / this run − 1 on the node where it is largest."""
    noise = {r["level"]: r for r in _rows("bench_noise.csv") if (r["mode"], r["scale"]) == ("hyper", "all")}
    levels = [{"level": k, "label": label, "pairs": int(noise[k]["pairs"]), "circuits": int(noise[k]["circuits"]),
               "median": float(noise[k]["median_abs"]), "p95": float(noise[k]["p95_abs"]),
               "median_txt": _sig2(noise[k]["median_abs"]), "p95_txt": _sig2(noise[k]["p95_abs"])} for k, label in NOISE_LEVELS]
    res = _rows("bench_resolved.csv")
    with_mf = [r for r in res if r["mf_over_best"]]
    pairs, resolved = sum(int(r["pairs"]) for r in res), sum(int(r["pairs_resolved"]) for r in res)
    rel = [r for r in _rows("bench_vs_release.csv") if (r["mode"], r["rqc_hyper"], r["identical"]) == ("hyper", "False", "True")]
    same = [r for r in rel if r["generator"] != "mf" and r["rel_ratio"]]
    dev = [abs(float(r["rel_ratio"]) - 1) for r in same]
    node = {(r["plan"], r["mode"]): r["node"] for r in _rows("p4full_timing.csv")}
    by_node = {}
    for r in rel:
        if r["ratio"]:
            by_node.setdefault(node[(r["release_plan"], "hyper")], []).append(1 / float(r["ratio"]))
    excess = {n: statistics.median(v) - 1 for n, v in by_node.items()}
    slow = max(excess, key=excess.get)
    rest = [v for n, v in excess.items() if n != slow]
    return _fig().write_doc("X8", "chart", {"title": "Noise, level by level, and what it resolves",
                                            "source": "results/bench_noise.csv, bench_resolved.csv, rr_noise_floor.csv, bench_vs_release.csv, p4full_timing.csv; src/notes/ext-benchmark.md"}, {
        "levels": levels, "by_level": {l["level"]: l for l in levels},
        "resolution": _resolution(), "resolution_txt": _sig2(_resolution()),
        "resolved": {"circuits": len(res), "with_mf": len(with_mf),
                     "from_mf": sum(r["best_beats_mf"] == "True" for r in with_mf),
                     "from_second": sum(r["best_beats_second"] == "True" for r in res),
                     "pairs": pairs, "pairs_resolved": resolved, "pairs_pct_txt": _pct(resolved / pairs, 0),
                     "spread_pct_txt": _pct(statistics.median(float(r["spread"]) for r in res) - 1, 0)},
        "vs_release": {"pairs": len(same), "rel_median_txt": _f2(statistics.median(float(r["rel_ratio"]) for r in same)),
                       "rel_p95_txt": _sig2(_quantile(dev, 0.95)),
                       "slow_node": slow, "slow_node_pct_txt": _pct(excess[slow], 0),
                       "rest_pct_txt": f"{_pct(min(rest), 0)}–{_pct(max(rest), 0)}"},
    })


SOLVERS = {"fc": "FlowCutter", "tamaki": "Tamaki", "jdrasil": "Jdrasil"}   # the three anytime solvers
LIMITS = [10.0, 1.0, 0.1]


def X9():
    """What a time limit buys. Per anytime solver and limit, over the 254 networks (bench_generation.csv, the
    first run of each configuration): `fallback` = the solver gave no decomposition and MinFill's plan was used;
    `no_plan` = the run gave no plan at all (one run, an error); `same` = its own plan, step for step the plan it
    gives at 10 s; `differs` = its own plan, another one. `too_large`: plans that were not run because they need over 15 GB of live tensors or have
    a step with more than 52 einsum labels (bench_table.csv, hyperindex). `total_pct_txt`: the contraction time
    summed over the plans timed at both limits, against the 10 s plans (bench_limits_summary.csv). `best`: the
    best of seven against MinFill with the anytime solvers at each limit (bench_limits_best.csv)."""
    gen = [r for r in _rows("bench_generation.csv") if r["repeat"] == "0" and r["generator"] in SOLVERS]
    plan = {(r["generator"], float(r["time_limit"]), r["network"]): r for r in gen}
    table = [r for r in _rows("bench_table.csv") if r["mode"] == "hyper" and r["generator"] in SOLVERS]
    summ = {(r["generator"], float(r["time_limit"])): r for r in _rows("bench_limits_summary.csv")}
    rows = []
    for s, name in SOLVERS.items():
        for lim in LIMITS:
            recs = [r for (g, l, _), r in plan.items() if (g, l) == (s, lim)]
            none = [r for r in recs if not r["hash"]]
            fb = [r for r in recs if r["hash"] and r["fallback"] == "True"]
            same = [r for r in recs if r["hash"] and r["fallback"] != "True" and r["hash"] == plan[(s, 10.0, r["network"])]["hash"]]
            big = sum(float(r["time_limit"]) == lim and r["generator"] == s and
                      r["timing_status"].startswith(("skipped: memory", "skipped: compile")) for r in table)
            ratio = float(summ[(s, lim)]["total_time_ratio"])
            rows.append({"solver": s, "name": name, "limit": lim, "limit_txt": f"{lim:g} s", "networks": len(recs),
                         "fallback": len(fb), "no_plan": len(none), "same": len(same),
                         "differs": len(recs) - len(fb) - len(none) - len(same),
                         "too_large": big, "timed_both": int(summ[(s, lim)]["timed_both"]),
                         "total_ratio": round(ratio, 4), "total_pct_txt": f"+{_pct(ratio - 1, 0)}" if lim != 10.0 else "",
                         "planning_median_txt": f"{float(summ[(s, lim)]['planning_s_median']):.1f}"})
    tag = {10.0: "10s", 1.0: "1s", 0.1: "100ms"}      # keys without a dot: a data-bind path splits on dots
    by = {f"{r['solver']}_{tag[r['limit']]}": r for r in rows}
    best = [{"limit": float(r["anytime_limit"]), "limit_txt": f"{float(r['anytime_limit']):g} s", "circuits": int(r["circuits"]),
             "saving_pct_txt": f"{float(r['saving_pct']):.1f}", "break_even_txt": f"{float(r['break_even_repeats']):,.0f}",
             "planning_median_txt": f"{float(r['planning_all_s_median']):.1f}", "best_is_mf": int(r["best_is_mf"])}
            for r in _rows("bench_limits_best.csv")]
    return _fig().write_doc("X9", "chart", {"title": "What a time limit buys",
                                            "source": "results/bench_generation.csv, bench_table.csv, bench_limits_summary.csv, bench_limits_best.csv; src/notes/ext-benchmark.md"}, {
        "rows": rows, "by_key": by, "networks": rows[0]["networks"], "limits": [f"{l:g} s" for l in LIMITS],
        "best": best,
    })


# ---- learning on top of the cost function, and which generators to run (src/notes/ext-residual-ranker.md) ---------

PICKS = [  # (predictor in rr_ranking_summary.csv, split, label, what is held out)
    ("flops", "cv", "the flop count", ""),
    ("paper_ndcg", "cv", "a ranker of the paper's kind, on our timings", "circuits held out"),
    ("paper_ndcg", "lofo", "a ranker of the paper's kind, on our timings", "a whole family held out"),
    ("cm", "cv", "the cost function", ""),
    ("res_order", "cv", "the cost function + a learned correction", "circuits held out"),
    ("res_order", "lofo", "the cost function + a learned correction", "a whole family held out"),
]


def _pick(r):
    regret = float(r["regret_rel_mean"])
    return {"within": float(r["tie_best"]), "within_txt": _pct(r["tie_best"]), "regret_txt": _pct(regret, 2 if regret < 0.1 else 1),
            "spearman_txt": _f2(r["spearman_median"]), "best_txt": _pct(r["same_best"])}


def X10():
    """Picks against the noise floor (rr_ranking_summary.csv, set bench_hyper, every timed plan of a circuit; 250
    circuits with at least two timed plans). `within`: share of circuits where the plan a predictor picks is
    within the benchmark's resolution of the fastest plan. `ceiling`: the same score for a second timing of the
    same plans in the same block (rr_noise_floor.csv, simulated from the measured differences between two
    timings of one plan). `paired` (rr_paired.csv): circuits on which the first predictor's pick is faster or
    slower than the second's by more than the resolution."""
    summ = {(r["predictor"], r["split"]): r for r in _rows("rr_ranking_summary.csv") if (r["set"], r["subset"]) == ("bench_hyper", "all")}
    rows = [{"key": f"{p}|{s}", "predictor": p, "label": label, "held_out": held, "group": "learned" if held else "fixed",
             **_pick(summ[(p, s)])} for p, s, label, held in PICKS]
    ceil = _one([r for r in _rows("rr_noise_floor.csv") if r["what"].startswith("second timing in the same block") and r["subset"] == "all"])
    pair = {(r["first"], r["second"], r["split"]): r for r in _rows("rr_paired.csv") if (r["set"], r["subset"]) == ("bench_hyper", "all")}
    pp = lambda a, b, s: {"faster": int(pair[(a, b, s)]["first_faster"]), "slower": int(pair[(a, b, s)]["second_faster"]),
                          "differ": int(pair[(a, b, s)]["first_faster"]) + int(pair[(a, b, s)]["second_faster"])}
    return _fig().write_doc("X10", "chart", {"title": "Picks against the noise floor",
                                             "source": "results/rr_ranking_summary.csv, rr_noise_floor.csv, rr_paired.csv; src/notes/ext-residual-ranker.md"}, {
        "rows": rows, "by_key": {r["key"]: r for r in rows}, "circuits": int(summ[("cm", "cv")]["circuits"]),
        "resolution_txt": _sig2(_resolution()),
        "ceiling": _pick(ceil),
        "paired": {"residual_vs_cm": {"circuits": pp("res_order", "cm", "cv"), "families": pp("res_order", "cm", "lofo")},
                   "cm_vs_flops": pp("cm", "flops", "cv"), "cm_vs_paper_families": pp("cm", "paper_ndcg", "lofo")},
    })


BY_N = [  # (strategy in rr_select_by_n.csv, key, label, label in the chart's legend, realisable)
    ("minfill", "minfill", "MinFill alone", "MinFill alone", True),
    ("mf+fc@1 | cm", "fc1", "MinFill + FlowCutter (1 s), the faster by the cost function", "MinFill + FlowCutter (1 s)", True),
    ("gate@N (cv) | cm", "gate", "the same, FlowCutter only above a flops threshold", "FlowCutter only above a flops threshold", True),
    ("all7 | cm", "all7", "all seven generators, the fastest by the cost function", "all seven generators", True),
    ("oracle_pay@N | oracle", "bound", "bound: the one generator worth running, known beforehand", "bound: the one generator worth running", False),
]


def _ratio_txt(v) -> str:
    return f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def X11():
    """Total time over MinFill's against the number N of contractions of every circuit (rr_select_by_n.csv; the
    229 benchmark circuits with a timed MinFill plan as one job; planning, selection and N contractions, over
    planning MinFill and N contractions of its plan; 95% bootstrap intervals over circuits). `gate`: FlowCutter at
    1 s only where the MinFill plan has at least 2^θ flops, θ chosen on training circuits for that N.
    `selector`: the learned selector `pay@N` (at most one extra generator, chosen from features of the network and
    of the MinFill plan) with circuits and with whole families held out, at N = SELECTOR_N, next to the threshold
    and to FlowCutter everywhere."""
    tab = {(r["strategy"], int(float(r["n"]))): r for r in _rows("rr_select_by_n.csv")}
    ns = sorted({n for _, n in tab})
    series = []
    for strat, key, label, short, real in BY_N:
        pts = [{"n": n, "ratio": float(tab[(strat, n)]["ratio"]), "lo": float(tab[(strat, n)]["lo"]), "hi": float(tab[(strat, n)]["hi"]),
                "txt": _ratio_txt(float(tab[(strat, n)]["ratio"]))} for n in ns]
        series.append({"key": key, "strategy": strat, "label": label, "short": short, "realisable": real, "points": pts})
    by = {s["key"]: s for s in series}
    best = []
    for i, n in enumerate(ns):      # the realisable strategy with the least total time; MinFill unless one is ahead by 0.1%
        k = min((s for s in series if s["realisable"]), key=lambda s: s["points"][i]["ratio"])
        best.append("minfill" if k["points"][i]["ratio"] > 0.999 else k["key"])
    sel = lambda strat: _ratio_txt(float(tab[(strat, SELECTOR_N)]["ratio"]))
    all7_first = next(n for i, n in enumerate(ns) if by["all7"]["points"][i]["ratio"] < min(by[k]["points"][i]["ratio"] for k in ("minfill", "fc1", "gate")))
    return _fig().write_doc("X11", "chart", {"title": "Total time against the number of contractions",
                                             "source": "results/rr_select_by_n.csv; src/notes/ext-residual-ranker.md"}, {
        "ns": ns, "n_txt": [f"{n:,}" for n in ns], "series": series, "by_key": by, "best": best,
        "circuits": int(_one([r for r in _rows("rr_select_summary.csv") if r["strategy"] == "minfill"])["circuits"]),
        "all7_first_n": all7_first, "all7_first_log10": round(math.log10(all7_first)),
        "selector": {"n": SELECTOR_N, "cv_txt": sel("pay@N (cv) | cm"), "lofo_txt": sel("pay@N (lofo) | cm"),
                     "gate_cv_txt": sel("gate@N (cv) | cm"), "gate_lofo_txt": sel("gate@N (lofo) | cm"),
                     "everywhere_txt": sel("mf+fc@1 | cm")},
    })


SELECTOR_N = 100
RECIPE = [("mf+fc@1 | cm", "fc1"), ("all7 | cm", "all7")]


def _nstar_txt(v) -> str:
    return f"{v:.1f}" if v < 10 else f"{v:,.0f}"


def X12():
    """The practical recipe, by the size of the MinFill plan (rr_select_by_flops.csv, rr_select_summary.csv): MinFill
    plus FlowCutter at 1 s against all seven generators, both picked by the cost function: share of the MinFill
    contraction time saved and break-even repeats of each group of circuits. `gate`: FlowCutter only above the
    flops threshold chosen on training circuits for N = SELECTOR_N (rr_select_summary.csv; the threshold's exponent
    per held-out fold is in rr_select_picks.csv.gz: the most frequent one, and the range). `rerun`: the
    full-process analysis on the benchmark's own plans next to the earlier one on the release's plans
    (rr_vs_full_process.csv; best of seven, and best of seven with the anytime solvers at 1 s)."""
    flo = {(r["flops_bin"], r["strategy"]): r for r in _rows("rr_select_by_flops.csv")}
    bins = []
    for label in [b for b, s in flo if s == "minfill"]:
        e = [int(x) for x in re.findall(r"\d+", label.replace("2^", "", 1))]
        row = {"bin": label, "lo": None if label.startswith("<") else e[0], "hi": None if label.startswith(">") else e[-1],
               "circuits": int(flo[(label, "minfill")]["circuits"])}
        for strat, key in RECIPE:
            r = flo[(label, strat)]
            row[key] = {"saving": float(r["saving_total"]), "saving_txt": _pct(r["saving_total"]), "nstar_txt": _nstar_txt(float(r["nstar_total"]))}
        bins.append(row)
    bins.sort(key=lambda b: -1 if b["lo"] is None else b["lo"])
    summ = {r["strategy"]: r for r in _rows("rr_select_summary.csv")}
    fc1, all7, gate = summ["mf+fc@1 | cm"], summ["all7 | cm"], summ[f"gate@{SELECTOR_N} (cv) | cm"]
    thr = Counter(int(float(r["threshold"])) for r in _rows_gz("rr_select_picks.csv.gz") if r["strategy"] == f"gate@{SELECTOR_N} (cv) | cm")
    vs = {r["strategy"]: r for r in _rows("rr_vs_full_process.csv")}
    o, o1 = vs["all7 | oracle"], vs["all7@1s | oracle"]
    strat = lambda r: {"saving_txt": _pct(r["saving_total"]), "nstar_txt": _nstar_txt(float(r["nstar_total"])),
                       "planning_median_txt": f"{float(r['planning_median_s']):.{2 if float(r['planning_median_s']) < 10 else 1}f}",
                       "slower_pct_txt": _pct(r["slower_than_mf"])}
    return _fig().write_doc("X12", "chart", {"title": "One fast extra generator, gated by size",
                                             "source": "results/rr_select_by_flops.csv, rr_select_summary.csv, rr_select_picks.csv.gz, rr_vs_full_process.csv; src/notes/ext-residual-ranker.md"}, {
        "bins": bins, "circuits": int(fc1["circuits"]),
        "fc1": strat(fc1), "all7": strat(all7),
        "kept_pct_txt": _pct(float(fc1["saving_total"]) / float(all7["saving_total"]), 0),
        "overhead_pct_txt": _pct(float(fc1["overhead_sum_s"]) / float(all7["overhead_sum_s"]), 0),
        "gate": {"n": SELECTOR_N, "nstar_txt": _nstar_txt(float(gate["nstar_total"])), "saving_txt": _pct(gate["saving_total"]),
                 "threshold_log2": thr.most_common(1)[0][0], "threshold_range": [min(thr), max(thr)],
                 "run_pct_txt": _pct(float(gate["generators_mean"]) - 1, 0)},
        "select_s_txt": f"{float(fc1['select_median_s']):.2f}",
        "rerun": {"saving_txt": _pct(o["saving_total"]), "saving_before_txt": _pct(o["fp_saving_total"]),
                  "nstar_txt": f"{float(o['nstar_total']):.0f}", "nstar_before_txt": f"{float(o['fp_nstar_total']):.0f}",
                  "nstar_1s_txt": f"{float(o1['nstar_total']):.0f}", "nstar_1s_assumed_txt": f"{float(o1['fp_nstar_total']):.0f}",
                  "circuits": int(o["circuits"]), "circuits_before": int(o["fp_circuits"])},
    })


BUILDERS = {f.__name__: f for f in [X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12]}
