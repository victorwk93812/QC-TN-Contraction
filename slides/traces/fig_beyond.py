"""fig_beyond.py — builders for the "beyond the paper" section (deck slides after the reproduction section).

Five results, all read from the repository's committed result files, never from results/raw/ and never typed:
  X1–X3    the whole process against plain MinFill   results/fp_*.csv   (experiments/fp_full_process.py),
                                                     notes src/notes/ext-full-process.md
  X4–X6    a calibrated cost function                results/cm_*.csv, results/cm_cal_v100_a.json
                                                     (experiments/cm_eval.py, python -m qctn.cost),
                                                     notes src/notes/ext-cost-model.md
  X7–X9    an open benchmark                         results/bench_*.csv (experiments/bench_*.py),
                                                     notes src/notes/ext-benchmark.md
  X10–X12  learning on the cost function, and        results/rr_*.csv (experiments/rr_*.py),
           which generators to run                   notes src/notes/ext-residual-ranker.md
  X13–X18  larger circuits (X17, X18: backups)       results/bl_*.csv (experiments/bl_*.py),
                                                     notes src/notes/ext-bench-large.md
  X19      extra baseline: the gate-order plan       results/bl_res_gate_order*.csv, bl_gate_order_sessions.csv
           (not one of the seven generators)         (experiments/bl_gate_order*.py), the same notes, S11
For the progress deck (deck/progress.html) only:
  X20      behind the memory limit: three groups     results/bl_sweep.csv, the same notes
  X21      the idea round on approximate contraction traces/ideas.py: entered by hand, the one exception to
                                                     "never typed" (notes/idea-facts.md)
  X22      the paper's circuits on our own plans     results/bench_limits_best.csv, bench_table.csv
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


# ---- larger circuits ---------------------------------------------------------------------------------------------

LC_GROUP = "candidates, large steps"   # the reference set: the 49 arithmetic-bound candidates of the reference session
LC_GN = "30.0"                         # Girvan–Newman counted with a 30 s limit: our choice, not the paper's
LC_GN_AS_RUN = "300.0"                 # ... and as it ran (up to 300 s): the variant every table carries
LC_SPLIT = 2000                        # tensors: the notes' split between the shallow wide grids and the deep narrow ones
LC_QUBITS = 22                         # qubits: up to here the gate-order plan, outside the seven, is mostly the fastest (notes S11)
LC_LARGE = 0.3                         # "large steps": over 30% of a plan's predicted time lies beyond the calibration grid
LC_ORDER = ["mf", "minfill_mrs", "minfillbg_mrs", "gn", "fc", "jdrasil", "tamaki"]
LC_SEEDS = ["42", "1", "2"]            # gate draws of bl_res_seeds.csv; 42 is the reference set's
LC_STRATEGIES = [  # (strategy in bl_res_strategies.csv, label on the slide, picks with the timings in hand)
    ("best7", "best of seven, 10 s limits", True),
    ("best7_1s", "best of seven, 1 s limits", True),
    ("model7", "all seven, the cost function's pick", False),
    ("flops7", "all seven, fewest flops", False),
    ("mf_fc1", "MinFill + FlowCutter at 1 s", True),
    ("mf_fc1_model", "the same two, the cost function's pick", False),
]


def _n_txt(v) -> str:
    """A break-even count: two decimals under 2, one under 20, whole numbers above; 'never' where nothing is saved."""
    if not math.isfinite(v):
        return "never"
    return f"{v:.2f}" if v < 2 else f"{v:.1f}" if v < 20 else f"{v:,.0f}"


def _lc_strategy(r):
    """One row of bl_res_strategies.csv (or of a table with its columns) as the texts the slides show."""
    planning = float(r["planning_median"])
    return {"circuits": int(r["circuits"]), "time_sum": float(r["time_sum"]), "time_sum_txt": f"{float(r['time_sum']):.1f}",
            "time_sum_txt2": f"{float(r['time_sum']):.2f}",
            "saved_sum_txt": _pct(r["saving_share_sum"], 0), "saved_median_txt": _pct(r["saving_share_median"], 0),
            "faster": int(r["faster_than_mf"]), "planning_sum_txt": f"{float(r['planning_sum']):,.0f}",
            "planning_median_txt": f"{planning:.{2 if planning < 10 else 1}f}",
            "breakeven_set": float(r["breakeven_set"]), "breakeven_set_txt": _n_txt(float(r["breakeven_set"])),
            "breakeven_median_txt": _n_txt(float(r["breakeven_median"])),
            "within_1": int(r["pays_within_1"]), "within_10": int(r["pays_within_10"]), "within_30": int(r["pays_within_30"]),
            "within_100": int(r["pays_within_100"]), "never": int(r["never"]), "failed_picks": int(r["failed_picks"])}


def _lc_table(name, group, gn=LC_GN):
    """{strategy: row} of a set-level table for one group of networks and one Girvan–Newman limit."""
    return {r["strategy"]: r for r in _rows(name) if r["group"] == group and r["gn_limit_s"] == gn}


def _lc_circuits(name, group, gn=LC_GN):
    """{network: {strategy: row}} of a per-network table (bl_res_circuits.csv, bl_res_add_circuits.csv)."""
    out = {}
    for r in _rows(name):
        if r["group"] == group and r["gn_limit_s"] == gn:
            out.setdefault(r["circuit"], {})[r["strategy"]] = r
    return out


def _lc_set(per, names, strategy):
    """Some networks as one job, with the definitions of bl_res_strategies.csv: summed saving over summed MinFill time, and
    summed planning overhead over summed saving."""
    rows = [per[n][strategy] for n in names]
    saving, t_mf = sum(float(r["saving_s"]) for r in rows), sum(float(r["t_mf"]) for r in rows)
    overhead = sum(float(r["overhead_s"]) for r in rows)
    n = [float(r["breakeven"]) for r in rows]
    return {"saved": saving / t_mf, "saved_txt": _pct(saving / t_mf, 0 if saving / t_mf >= 0.01 else 1),
            "breakeven_txt": _n_txt(overhead / saving if saving > 0 else math.inf), "t_mf_sum_txt": f"{t_mf:.1f}",
            "within_1": sum(v <= 1 for v in n), "within_10": sum(v <= 10 for v in n), "never": sum(not math.isfinite(v) for v in n)}


def X13():
    """Larger circuits: where a MinFill contraction takes seconds, and the reference set.

    `steps`: bl_families.csv summed over the catalog's families (networks swept; MinFill's plan fits the card; fits and is
    predicted at 1 s or more; of those, the arithmetic-bound ones), then the reference set: the 49 arithmetic-bound
    candidates of bl_res_circuits.csv (group LC_GROUP), with their MinFill times as measured. `grids` counts the distinct
    RQC grids among their names (RQC_<rows>_<columns>_<depth>). `strategies`: bl_res_strategies.csv with Girvan–Newman
    counted at a 30 s limit (LC_GN, our choice); `gn` has the same with Girvan–Newman as it ran, up to 300 s.
    `quartiles`: of the per-network best-of-seven saving (linear interpolation). `session`: the reference session's tasks
    in bl_sessions.csv (ids s1-…), their seconds summed."""
    fam = _rows("bl_families.csv")
    tot = lambda k: sum(int(r[k]) for r in fam)
    per = _lc_circuits("bl_res_circuits.csv", LC_GROUP)
    best = [d["best7"] for d in per.values()]
    t_mf = [float(r["t_mf"]) for r in best]
    share = [float(r["saving_share"]) for r in best]
    tab, run = _lc_table("bl_res_strategies.csv", LC_GROUP), _lc_table("bl_res_strategies.csv", LC_GROUP, LC_GN_AS_RUN)
    rows = [{"key": k, "label": label, "oracle": oracle, **_lc_strategy(tab[k])} for k, label, oracle in LC_STRATEGIES]
    sess = [r for r in _rows("bl_sessions.csv") if r["session"].startswith("s1-")]
    steps = [("swept", "networks swept, in the catalog's families", tot("swept")),
             ("fits", "MinFill's plan fits the card", tot("fits")),
             ("fits_1s", "… and takes a second or more", tot("fits_1s")),
             ("arithmetic", "… most of it in large steps", tot("fits_1s_device_bound")),
             ("reference", "the reference set, timed with the seven generators' plans", len(per))]
    steps = [{"key": k, "label": label, "n": n, "n_txt": f"{n:,}"} for k, label, n in steps]
    return _fig().write_doc("X13", "chart", {"title": "Larger circuits: the range and the reference set",
                                             "source": "results/bl_families.csv, bl_res_circuits.csv, bl_res_strategies.csv, bl_sessions.csv; src/notes/ext-bench-large.md"}, {
        "steps": steps, "by_step": {s["key"]: s for s in steps},
        "sweep": {"families": len(fam), "memory": tot("memory"), "memory_txt": f"{tot('memory'):,}", "labels": tot("labels")},
        "reference": {"circuits": len(per), "families": dict(Counter(r["family"] for r in best)),
                      "grids": len({tuple(r["circuit"].split("_")[1:3]) for r in best if r["family"] == "RQC"}),
                      "t_mf_min_txt": f"{min(t_mf):.1f}", "t_mf_max_txt": f"{max(t_mf):.1f}", "t_mf_sum_txt": f"{sum(t_mf):.1f}",
                      "no_saving": sum(s == 0 for s in share),
                      "quartiles": {"q25_txt": _pct(_quantile(share, 0.25), 0), "median_txt": _pct(_quantile(share, 0.5), 0),
                                    "q75_txt": _pct(_quantile(share, 0.75), 0)},
                      "fastest_by": [{"key": g, "name": GEN_NAMES[g], "networks": n} for g, n in Counter(r["pick"] for r in best).most_common()]},
        "strategies": rows, "by_strategy": {r["key"]: r for r in rows},
        "gn": {"limit_s": int(float(LC_GN)), "as_run_s": int(float(LC_GN_AS_RUN)),
               "best7_breakeven_txt": _n_txt(float(run["best7"]["breakeven_set"])),
               "best7_1s_breakeven_txt": _n_txt(float(run["best7_1s"]["breakeven_set"])),
               "planning_sum_txt": f"{float(run['best7']['planning_sum']):,.0f}"},
        "session": {"tasks": len(sess), "gpu_hours_txt": f"{sum(float(r['seconds']) for r in sess) / 3600:.1f}",
                    "device": sorted({r["device"] for r in sess})[0].removeprefix("Tesla "), "nodes": sorted({r["node"] for r in sess})},
    })


def X14():
    """Break-even per network of the reference set, sorted, for three strategies (bl_res_circuits.csv, column `breakeven`:
    the strategy's planning overhead over its saving per contraction; a network without a saving never breaks even), next
    to the set's break-even (bl_res_strategies.csv: summed overhead over summed saving, every network contracted N times)."""
    per = _lc_circuits("bl_res_circuits.csv", LC_GROUP)
    tab = _lc_table("bl_res_strategies.csv", LC_GROUP)
    labels = {k: label for k, label, _ in LC_STRATEGIES}
    series = []
    for key in ("best7", "best7_1s", "mf_fc1"):
        n = sorted(v for v in (float(d[key]["breakeven"]) for d in per.values()) if math.isfinite(v))
        series.append({"key": key, "label": labels[key], "values": n, "with_saving": len(n), "never": len(per) - len(n),
                       "min_txt": _n_txt(n[0]), "median_txt": _n_txt(statistics.median(n)), "max_txt": _n_txt(n[-1]),
                       "set": float(tab[key]["breakeven_set"]), "set_txt": _n_txt(float(tab[key]["breakeven_set"])),
                       "within_1": sum(v <= 1 for v in n), "within_10": sum(v <= 10 for v in n)})
    return _fig().write_doc("X14", "chart", {"title": "Break-even per network, sorted",
                                             "source": "results/bl_res_circuits.csv, bl_res_strategies.csv; src/notes/ext-bench-large.md"}, {
        "circuits": len(per), "series": series, "by_key": {s["key"]: s for s in series},
        "axis": {"lo": 0.2, "hi": 2000, "ticks": [1, 10, 100, 1000]},
    })


def X15():
    """Saving against the MinFill time, one point per network: the reference set and the 40 networks of other depths added
    after it (bl_res_add_circuits.csv, group 'added: more depths'), for the best of seven and for MinFill + FlowCutter at
    1 s. `wide`: at most LC_SPLIT tensors (the notes' split: the shallow, wide grids; above it the deep circuits on 16 to 24
    qubits). `small`: at most LC_QUBITS qubits, the boundary of the gate-order result (notes S11: up to 22 qubits a plan
    outside the seven is mostly the fastest; no reference network has 23). `by_size` and `by_qubits`: the reference set's
    two halves as one job each, summed from the per-network rows with the definitions of bl_res_strategies.csv
    (`_lc_set`); every saving and break-even in them is among the seven generators' plans, in the reference session.
    `added` and `combined` are rows of bl_res_add_strategies.csv and
    bl_res_combined.csv; the networks with other gate draws (X17) repeat reference networks and are in neither the points
    nor `combined`."""
    ref = _lc_circuits("bl_res_circuits.csv", LC_GROUP)
    add = _lc_circuits("bl_res_add_circuits.csv", "added: more depths")
    qubits = {r["circuit"]: int(r["qubits"]) for name in ("bl_res_plans.csv", "bl_res_add_plans.csv") for r in _rows(name)}
    points = []
    for name, per in (("reference", ref), ("added", add)):
        for c, d in per.items():
            b = d["best7"]
            points.append({"circuit": c, "set": name, "tensors": int(b["tensors"]), "wide": int(b["tensors"]) <= LC_SPLIT,
                           "qubits": qubits[c], "small": qubits[c] <= LC_QUBITS,
                           "t_mf": round(float(b["t_mf"]), 4), "best7": round(float(b["saving_share"]), 4),
                           "mf_fc1": round(float(d["mf_fc1"]["saving_share"]), 4)})
    wide = [c for c, d in ref.items() if int(d["best7"]["tensors"]) <= LC_SPLIT]
    deep = [c for c in ref if c not in wide]
    small = [c for c in ref if qubits[c] <= LC_QUBITS]
    large = [c for c in ref if c not in small]
    size = lambda names: {"circuits": len(names), "qubits_txt": f"{min(qubits[c] for c in names)} to {max(qubits[c] for c in names)}",
                          **{k: _lc_set(ref, names, k) for k in ("best7", "best7_1s", "mf_fc1")}}
    pick = lambda tab: {k: _lc_strategy(tab[k]) for k in ("best7", "best7_1s", "model7", "mf_fc1")}
    comb = _lc_table("bl_res_combined.csv", "combined")
    return _fig().write_doc("X15", "chart", {"title": "Saving against the MinFill time, by the size of the network",
                                             "source": "results/bl_res_circuits.csv, bl_res_add_circuits.csv, bl_res_add_strategies.csv, bl_res_combined.csv; src/notes/ext-bench-large.md"}, {
        "points": points, "split": LC_SPLIT, "split_txt": f"{LC_SPLIT:,}",
        "panels": [{"key": "best7", "label": "best of seven"}, {"key": "mf_fc1", "label": "MinFill + FlowCutter at 1 s"}],
        "sets": {"reference": len(ref), "added": len(add)}, "axis": {"t_max": 8},
        "by_size": {"wide": size(wide), "deep": size(deep)},
        "by_qubits": {"small": size(small), "large": size(large)},
        "qubit_split": {"below": LC_QUBITS, "above": min(qubits[c] for c in large),
                        "added_small": sum(qubits[c] <= LC_QUBITS for c in add)},
        "added": pick(_lc_table("bl_res_add_strategies.csv", "added: more depths")),
        "combined": {**pick(comb), "circuits": int(comb["best7"]["circuits"]), "t_mf_sum_txt": f"{float(comb['best7']['t_mf_sum']):.1f}",
                     "gn_as_run_breakeven_txt": _n_txt(float(_lc_table("bl_res_combined.csv", "combined", LC_GN_AS_RUN)["best7"]["breakeven_set"]))},
    })


def X16():
    """The cost model on the larger circuits' plans.

    `points`: every distinct plan of the seven generators timed in the reference session (bl_res_plans.csv, timing ok):
    the measured mean against the seconds predicted with the stored calibration (pred_a_s, uncorrected). A plan that
    several generators return is counted once, under the first of LC_ORDER (MinFill first) and at its longest limit, which
    gives the per-generator counts of bl_res_model.csv. Classes: Tamaki's plans with large steps, other plans with large
    steps (LC_LARGE), plans of small steps. `bias`: bl_res_model.csv, the median of predicted / measured − 1 on the
    large-step plans, per generator. `picks`: bl_res_strategies.csv, the contraction time of the 49 reference networks
    summed. `ranking`: bl_res_ranking.csv with the stored calibration, the reference networks with at least three timed
    plans. `memory`: bl_res_memory.csv and bl_res_add_memory.csv, by the count with copies. `predicted`: bl_res_predicted.csv,
    stage 1's predicted best generator against the measured one on the reference networks."""
    timed = [r for r in _rows("bl_res_plans.csv") if r["timing"] == "ok"]
    plans = {}
    for r in sorted(timed, key=lambda r: (LC_ORDER.index(r["generator"]), -float(r["time_limit"] or 99))):
        plans.setdefault((r["circuit"], r["plan"]), r)
    cls = lambda r: "small" if float(r["beyond_grid_share"]) <= LC_LARGE else "tamaki" if r["generator"] == "tamaki" else "large"
    points = sorted(([round(float(r["mean"]), 5), round(float(r["pred_a_s"]), 5), cls(r)] for r in plans.values()),
                    key=lambda p: (p[2] == "tamaki", p[0]))
    model = {(r["set"], r["kind"].split(" (")[0]): r for r in _rows("bl_res_model.csv")}
    low = lambda r: _pct(-float(r["a_median"]))
    gens = [{"key": g, "name": GEN_NAMES[g], "plans": int(model[(f"generator {g}", "large steps")]["plans"]),
             "low_txt": low(model[(f"generator {g}", "large steps")]), "low": -float(model[(f"generator {g}", "large steps")]["a_median"])} for g in LC_ORDER]
    others = [g["low"] for g in gens if g["key"] not in ("mf", "tamaki")]
    tab = _lc_table("bl_res_strategies.csv", LC_GROUP)
    ref = set(_lc_circuits("bl_res_circuits.csv", LC_GROUP))
    rank = [r for r in _rows("bl_res_ranking.csv") if r["group"] == LC_GROUP and r["calibration"] == "a"]
    mem = {(r["plans"], r["count_with_copies_gb"]): r for r in _rows("bl_res_memory.csv")}
    mem_add = {(r["plans"], r["count_with_copies_gb"]): r for r in _rows("bl_res_add_memory.csv")}
    n = lambda tab_, who, bin_, col: int(float(tab_[(who, bin_)][col])) if (who, bin_) in tab_ else 0
    edge = "(11.0, 13.0]"
    ran = n(mem, "other generators", edge, "ran") + n(mem_add, "other generators", edge, "ran")
    oom = n(mem, "other generators", edge, "out_of_memory") + n(mem_add, "other generators", edge, "out_of_memory")
    pred = [r for r in _rows("bl_res_predicted.csv") if r["circuit"] in ref]
    return _fig().write_doc("X16", "chart", {"title": "The cost model on the larger circuits' plans",
                                             "source": "results/bl_res_plans.csv, bl_res_model.csv, bl_res_strategies.csv, bl_res_ranking.csv, bl_res_memory.csv, bl_res_add_memory.csv, bl_res_predicted.csv; src/notes/ext-bench-large.md"}, {
        "points": points, "plans": len(points), "classes": dict(Counter(p[2] for p in points)), "axis": {"lo": 0.02, "hi": 20},
        "bias": {"generators": gens, "by_key": {g["key"]: g for g in gens},
                 "large_plans": int(model[("all", "large steps")]["plans"]), "large_txt": low(model[("all", "large steps")]),
                 "others_range_txt": f"{100 * min(others):.0f}–{100 * max(others):.0f}"},
        "picks": {"circuits": int(tab["best7"]["circuits"]), "minfill_txt": f"{float(tab['minfill']['time_sum']):.1f}",
                  "oracle_txt": f"{float(tab['best7']['time_sum']):.2f}", "model_txt": f"{float(tab['model7']['time_sum']):.2f}",
                  "flops_txt": f"{float(tab['flops7']['time_sum']):.1f}", "failed_picks": int(tab["model7"]["failed_picks"])},
        "ranking": {"networks": len(rank), "spread_median_txt": f"{statistics.median(float(r['spread']) for r in rank):.1f}",
                    "same_best_pct_txt": _pct(sum(r["same_best_model"] == "True" for r in rank) / len(rank), 0),
                    "regret_model_txt": _pct(statistics.fmean(float(r["regret_model"]) for r in rank)),
                    "regret_flops_txt": _pct(statistics.fmean(float(r["regret_flops"]) for r in rank), 0)},
        "memory": {"edge_lo": 11, "edge_hi": 13, "others_ran": ran, "others_oom": oom, "others": ran + oom,
                   "extension_oom": sum(n(mem, g, edge, "out_of_memory") for g in ("cotengra_flops", "cotengra_seconds")),
                   "below_ran": n(mem, "all", "(0.0, 8.0]", "ran") + n(mem, "all", "(8.0, 11.0]", "ran"),
                   "below_oom": n(mem, "all", "(0.0, 8.0]", "out_of_memory") + n(mem, "all", "(8.0, 11.0]", "out_of_memory"),
                   "minfill_ran": sum(n(t, "MinFill", b, "ran") for t in (mem, mem_add) for b in ("(0.0, 8.0]", "(8.0, 11.0]", edge)),
                   "minfill_oom": sum(n(t, "MinFill", b, "out_of_memory") for t in (mem, mem_add) for b in ("(0.0, 8.0]", "(8.0, 11.0]", edge))},
        "predicted": {"circuits": len(pred), "same_best": sum(r["best_pred_generator"] == r["best_measured_generator"] for r in pred)},
    })


def X17():
    """Twelve reference networks built again with two other gate draws (bl_res_seeds.csv; seed 42 is the reference draw):
    the MinFill time, the generator of the fastest plan and the best-of-seven saving per draw. A draw without a MinFill
    time: MinFill's plan doesn't fit the card there. `compared`: the networks with a MinFill time in at least two draws;
    `same_best` and `holds` (savings within 10 points across the draws) are counted among those. `set`: the networks of
    the other draws as one job (bl_res_add_strategies.csv, group 'added: other gate draws')."""
    rows = []
    for r in _rows("bl_res_seeds.csv"):
        _, a, b, depth = r["base"].split("_")
        draws = []
        for s in LC_SEEDS:
            fits = r[f"t_mf_{s}"] != ""
            draws.append({"seed": int(s), "fits": fits, "best": r[f"best_{s}"], "best_name": GEN_NAMES.get(r[f"best_{s}"], ""),
                          "t_mf_txt": f"{float(r[f't_mf_{s}']):.2f}" if fits else "",
                          "saving": float(r[f"saving_{s}"]) if fits else None,
                          "saving_txt": _pct(r[f"saving_{s}"], 0) if fits else ""})
        rows.append({"base": r["base"], "label": f"{a}×{b}, depth {depth}", "draws": draws, "with_minfill": int(r["draws_with_minfill"]),
                     "same_best": r["same_best_generator"] == "True", "holds": r["saving_holds"] == "True",
                     "spread": float(r["t_mf_spread"])})
    rows.sort(key=lambda x: (x["draws"][0]["saving"], x["base"]))
    multi = [x for x in rows if x["with_minfill"] >= 2]
    tab = _lc_table("bl_res_add_strategies.csv", "added: other gate draws")
    return _fig().write_doc("X17", "chart", {"title": "Twelve networks, three gate draws",
                                             "source": "results/bl_res_seeds.csv, bl_res_add_strategies.csv; src/notes/ext-bench-large.md"}, {
        "rows": rows, "seeds": [int(s) for s in LC_SEEDS], "networks": len(rows), "compared": len(multi),
        "same_best": sum(x["same_best"] for x in multi), "holds": sum(x["holds"] for x in multi),
        "moved": [x["label"] for x in multi if not x["holds"]],
        "over_memory": sum(any(not d["fits"] for d in x["draws"]) for x in rows),
        "spread_max_txt": f"{max(x['spread'] for x in rows):.2f}",
        "set": {k: _lc_strategy(tab[k]) for k in ("best7", "best7_1s", "mf_fc1")},
    })


LC_OBJECTIVES = [("flops", "cotengra's own objective (flops)"), ("seconds", "seconds predicted by this project's cost function")]


def X18():
    """Extension: cotengra search. Not one of the paper's seven generators; `label` is the tables' own.

    bl_res_cotengra_summary.csv, the 49 reference networks: per objective, the plans that pass the memory rule, that ran,
    and that are faster or slower than the best of seven by more than the resolution; the search's planning seconds and
    trials at the median; the contraction times summed over the networks where its plan ran, next to the best of seven's
    there. `neither`: networks − (ran with one objective + ran with the other − ran with both). `frontier_only`: the
    frontier networks of bl_res_cotengra.csv where a plan of the search was timed and no plan of the seven ran."""
    summ = {r["group"]: r for r in _rows("bl_res_cotengra_summary.csv")}
    s = summ[LC_GROUP]
    objectives = [{"key": k, "label": label, "fit": int(s[f"{k}_fit_by_rule"]), "ran": int(s[f"{k}_ran"]),
                   "faster": int(s[f"{k}_faster_than_best7"]), "slower": int(s[f"{k}_slower_than_best7"]),
                   "trials_median": int(float(s[f"{k}_trials_median"])), "planning_median_txt": f"{float(s[f'{k}_planning_median']):.1f}",
                   "sum_txt": f"{float(s[f'{k}_sum_s']):.1f}", "best7_sum_txt": f"{float(s[f'best7_sum_where_{k}_ran']):.1f}"}
                  for k, label in LC_OBJECTIVES]
    rows = _rows("bl_res_cotengra.csv")
    frontier = [r for r in rows if r["group"] == "frontier"]
    return _fig().write_doc("X18", "chart", {"title": "Extension: cotengra search",
                                             "source": "results/bl_res_cotengra_summary.csv, bl_res_cotengra.csv; src/notes/ext-bench-large.md"}, {
        "label": s["label"], "networks": int(s["networks"]), "objectives": objectives, "by_key": {o["key"]: o for o in objectives},
        "neither": int(s["networks"]) - (int(s["flops_ran"]) + int(s["seconds_ran"]) - int(s["both_ran"])),
        "best7_planning_median_txt": f"{float(s['best7_planning_median']):.1f}",
        "trials_median_all": sorted({int(float(summ['all'][f'{k}_trials_median'])) for k, _ in LC_OBJECTIVES}),
        "frontier": {"networks": len(frontier),
                     "only": sum(1 for r in frontier if not r["best7_s"] and "ok" in (r["flops_timing"], r["seconds_timing"]))},
    })


# ---- extra baseline: the gate-order plan (src/notes/ext-bench-large.md, S11) ---------------------------------------
GO_SESSION = "g1"                      # the session that timed MinFill's plan, the best of seven and gate order in one block
GO_SMALL = ["16 to 18", "19 to 22"]    # the qubit bins of bl_res_gate_order_summary.csv up to the boundary
GO_LARGE = ["24, 25", "27, 28", "30 to 36", "over 36"]
GO_EXAMPLE = "RQC_4_5_258"             # the notes' example: a deep 20-qubit grid
GO_STRATEGIES = [  # (strategy in bl_res_gate_order_strategies.csv, label)
    ("minfill", "MinFill alone"),
    ("best7", "best of seven"),
    ("mf_gate", "MinFill + gate order, the faster of the two"),
    ("mf_gate_model", "the same two, the cost function's pick"),
    ("best7_gate", "best of eight: the seven and gate order"),
    ("gate_order", "gate order alone, where the state vector fits"),
]
GO_FASTEST = {"gate order": "gate", "seven": "seven", "seven (only plan that ran)": "seven_only", "tie": "tie"}


def _go_name(circuit: str) -> str:
    """RQC_4_5_258 → 'RQC 4x5, depth 258'; RANDOM_19 → 'Random 19'."""
    p = circuit.split("_")
    return f"RQC {p[1]}x{p[2]}, depth {p[3]}" if p[0] == "RQC" else f"{p[0].capitalize()} {p[1]}"


def _go_strategy(r):
    be = float(r["breakeven_set"])
    return {"circuits": int(r["circuits"]), "time_sum": float(r["time_sum"]), "time_sum_txt": f"{float(r['time_sum']):.1f}",
            "t_mf_sum_txt": f"{float(r['t_mf_sum']):.1f}", "saved_txt": _pct(r["saving_share_sum"], 0),
            "planning_sum": float(r["planning_sum"]),
            "planning_sum_txt": f"{float(r['planning_sum']):,.0f}" if float(r["planning_sum"]) >= 100 else f"{float(r['planning_sum']):.1f}" if float(r["planning_sum"]) >= 1 else f"{float(r['planning_sum']):.2f}",
            "breakeven_set_txt": "under 0.01" if 0 < be < 0.01 else "0" if be == 0 else _n_txt(be),
            "faster": int(r["faster_than_mf"]), "slower": int(r["slower_than_mf"]), "within_1": int(r["pays_within_1"]), "never": int(r["never"])}


def X19():
    """Extra baseline: the gate-order plan. Not one of the paper's seven generators; `label` is the tables' own.

    One session (GO_SESSION) timed MinFill's plan, the fastest plan of the seven and the gate-order plan back to back
    on each of the 49 reference networks (bl_res_gate_order.csv, hyperindex mode; `gate` is null where the state
    vector doesn't fit and the plan was not attempted). `networks` is sorted by qubits, then tensors. `counts`,
    `by_qubits` and `frontier`: bl_res_gate_order_summary.csv. `small` and `large` add up the table's qubit bins on
    either side of the boundary (GO_SMALL, GO_LARGE); `crossover` is the largest qubit count of the first and the
    smallest of the second among the networks. `strategies`: bl_res_gate_order_strategies.csv, session GO_SESSION, all
    49 networks; `reference`: the same table's best-of-seven row of the reference session (s1), whose numbers the
    larger-circuits slides carry. `planning`: the seconds it took to write the gate-order plan's steps down, over the
    49 networks. `frontier.any_ran` = networks − none_ran, and `seven_ran` = any_ran − gate_only (standard limits).
    `model`: bl_res_gate_order_model.csv, predicted / measured − 1 at the median with the stored calibration and with
    the session's own; `model.low` is the range of those medians over the rows from 24 qubits (hyperindex) and from
    the 19-to-22 bin (dense) that hold more than one plan. `memory`: bl_res_gate_order_memory.csv."""
    rows = [r for r in _rows("bl_res_gate_order.csv") if r["group"] == LC_GROUP]
    rows.sort(key=lambda r: (int(r["qubits"]), int(r["tensors"]), r["circuit"]))
    num = lambda s: round(float(s), 4) if s else None
    nets = [{"circuit": r["circuit"], "name": _go_name(r["circuit"]), "qubits": int(r["qubits"]), "tensors": int(r["tensors"]),
             "mf": num(r["mf_s"]), "best7": num(r["best7_s"]), "gate": num(r["gate_hyper_s"]) if r["gate_hyper_status"] == "ok" else None,
             "best7_generator": GEN_NAMES[r["best7_generator"]], "fastest": GO_FASTEST[r["fastest"]]} for r in rows]
    summ = {(r["cut"], r["bin"]): r for r in _rows("bl_res_gate_order_summary.csv")}
    ref, fro = summ[("group", LC_GROUP)], summ[("group", "frontier")]
    bins = []
    for b in GO_SMALL + GO_LARGE:
        s = summ[("reference set, by qubits", b)]
        ratio = float(s["gate_over_best7_median"]) if s["gate_over_best7_median"] else None
        bins.append({"bin": b, "networks": int(s["networks"]), "gate_ran": int(s["gate_ran"]), "gate_fastest": int(s["gate_fastest"]),
                     "seven_fastest": int(s["seven_fastest"]), "tie": int(s["tie"]),
                     "ratio_median_txt": "" if ratio is None else f"{ratio:.2f}" if ratio < 1 else f"{ratio:.1f}" if ratio < 10 else f"{ratio:.0f}",
                     "mf_sum_txt": f"{float(s['mf_sum_s']):.1f}", "best7_sum_txt": f"{float(s['best7_sum_s']):.1f}",
                     "with_gate_sum_txt": f"{float(s['with_gate_sum_s']):.1f}"})
    side = lambda names: {k: sum(b[k] for b in bins if b["bin"] in names) for k in ("networks", "gate_ran", "gate_fastest", "seven_fastest", "tie")}
    small, large = side(GO_SMALL), side(GO_LARGE)
    large["not_fit"] = large["networks"] - large["gate_ran"]
    n_small = small["networks"]
    strat = {(r["session"], r["strategy"]): r for r in _rows("bl_res_gate_order_strategies.csv") if r["cut"] == "all"}
    strategies = [{"key": k, "label": label, **_go_strategy(strat[(GO_SESSION, k)])} for k, label in GO_STRATEGIES]
    s1 = strat[("s1", "best7")]
    ex = _one([r for r in rows if r["circuit"] == GO_EXAMPLE])
    plan = [float(r["gate_planning_s"]) for r in rows]
    sess = [r for r in _rows("bl_gate_order_sessions.csv") if r["session"].startswith(f"{GO_SESSION}-")]
    load = [float(r[k]) for r in sess for k in ("load1_start", "load1_end", "load1_blocks_median")]
    model = [r for r in _rows("bl_res_gate_order_model.csv") if r["qubits"] != "all"]
    low = [abs(float(r[k])) for r in model for k in ("stored_median", "session_median")
           if int(r["plans"]) > 1 and ((r["mode"] == "hyper" and r["qubits"] in ("24, 25", "27, 28")) or (r["mode"] == "dense" and r["qubits"] != "16 to 18"))]
    mem = {(r["mode"], r["qubits"]): r for r in _rows("bl_res_gate_order_memory.csv")}
    signed = lambda s: ("+" if float(s) > 0 else "") + _pct(s, 0)
    return _fig().write_doc("X19", "chart", {"title": "Extra baseline: the gate-order plan",
                                             "source": "results/bl_res_gate_order.csv, bl_res_gate_order_summary.csv, bl_res_gate_order_strategies.csv, bl_res_gate_order_model.csv, bl_res_gate_order_memory.csv, bl_gate_order_sessions.csv; src/notes/ext-bench-large.md (S11)"}, {
        "label": ref["label"], "networks": nets, "axis": {"lo": 0.1, "hi": 20},
        "counts": {"networks": int(ref["networks"]), "gate_ran": int(ref["gate_ran"]), "not_fit": int(ref["gate_not_attempted"]),
                   "gate_fastest": int(ref["gate_fastest"]), "seven_fastest": int(ref["seven_fastest"]), "tie": int(ref["tie"]),
                   "gate_faster_than_mf": int(ref["gate_faster_than_mf"]),
                   "t_mf_min_txt": f"{min(n['mf'] for n in nets):.1f}", "t_mf_max_txt": f"{max(n['mf'] for n in nets):.1f}",
                   "with_gate_both_modes_sum_txt": f"{float(ref['with_gate_both_modes_sum_s']):.1f}"},
        "by_qubits": bins, "small": small, "large": large,
        "crossover": {"below": max(n["qubits"] for n in nets[:n_small]), "above": min(n["qubits"] for n in nets[n_small:])},
        "strategies": strategies, "by_strategy": {s["key"]: s for s in strategies},
        "reference": {"session": "s1", "saved_txt": _pct(s1["saving_share_sum"], 0), "breakeven_set_txt": _n_txt(float(s1["breakeven_set"])),
                      "t_mf_sum_txt": f"{float(s1['t_mf_sum']):.1f}", "time_sum_txt": f"{float(s1['time_sum']):.1f}"},
        "planning": {"median_ms_txt": f"{1e3 * statistics.median(plan):.1f}", "max_ms_txt": f"{1e3 * max(plan):.1f}", "sum_s_txt": f"{sum(plan):.2f}"},
        "example": {"circuit": ex["circuit"], "name": _go_name(ex["circuit"]), "qubits": int(ex["qubits"]), "tensors": int(ex["tensors"]),
                    "mf": num(ex["mf_s"]), "best7": num(ex["best7_s"]), "gate": num(ex["gate_hyper_s"]),
                    "mf_txt": f"{float(ex['mf_s']):.2f}", "best7_txt": f"{float(ex['best7_s']):.2f}", "gate_txt": f"{float(ex['gate_hyper_s']):.2f}",
                    "gate_dense_txt": f"{float(ex['gate_dense_s']):.2f}", "best7_generator": GEN_NAMES[ex["best7_generator"]],
                    "mf_over_gate_txt": f"{float(ex['mf_s']) / float(ex['gate_hyper_s']):.1f}",
                    "best7_over_gate_txt": f"{float(ex['best7_s']) / float(ex['gate_hyper_s']):.1f}"},
        "frontier": {"networks": int(fro["networks"]), "gate_ran": int(fro["gate_ran"]), "gate_only": int(fro["gate_only_plan"]),
                     "none_ran": int(fro["none_ran"]), "any_ran": int(fro["networks"]) - int(fro["none_ran"]),
                     "seven_ran": int(fro["networks"]) - int(fro["none_ran"]) - int(fro["gate_only_plan"])},
        "session": {"id": GO_SESSION, "tasks": len(sess), "nodes": sorted({r["node"] for r in sess}),
                    "load_min_txt": f"{min(load):.0f}", "load_max_txt": f"{max(load):.0f}",
                    "gpu_hours_txt": f"{sum(float(r['seconds']) for r in sess) / 3600:.2f}"},
        "model": {"rows": [{"mode": r["mode"], "mode_name": MODE_NAMES[r["mode"]], "qubits": r["qubits"], "plans": int(r["plans"]),
                            "stored_txt": signed(r["stored_median"]), "session_txt": signed(r["session_median"])} for r in model],
                  "low": {"min_txt": f"{100 * min(low):.0f}", "max_txt": f"{100 * max(low):.0f}"}},
        "memory": {"gb_27_txt": f"{float(mem[('hyper', '27')]['count_with_copies_gb']):.1f}",
                   "gb_28_txt": f"{float(mem[('hyper', '28')]['count_with_copies_gb']):.1f}",
                   "attempted": sum(int(r["plans"]) for r in mem.values()), "ran": sum(int(r["ran"]) for r in mem.values())},
    })


# ---- the progress deck (deck/slides/progress.html): the memory limit's split, the idea round, the paper's circuits ----
LC_LIMIT_GB = 13.0                     # the sweep's memory rule: the count with copies of MinFill's plan, on a 16 GB card
GO_FIT_QUBITS = 28                     # the gate-order plan's count with copies is 5 state vectors: 10 GB at 28 qubits
WALL_QFT = ["QFT", "QFT_IQFT", "QFT_qasm"]


def _distinct_networks(rows):
    """One row per network, as experiments/bl_sizes.py distinct_networks does: in a generated series two names can give
    the same circuit (the same series, gate count and tensor count); the smaller parameter is kept."""
    size = lambda r: float(m.group(1)) if (m := re.search(r"(\d+)$", r["circuit"])) else math.inf
    seen, keep = set(), []
    for r in sorted(rows, key=lambda r: (r["series"], size(r), r["circuit"])):
        key = (r["series"], r["gates"], r["tensors"])
        dup, _ = key in seen, seen.add(key)
        if not (dup and r["gates"] != "" and not r["series"].startswith("qasm:")):
            keep.append(r)
    return keep


def X20():
    """The networks whose MinFill plan is over the memory limit, by the cheapest exact way to open them.

    results/bl_sweep.csv, one row per distinct network of the catalog's families (the filter behind bl_families.csv and
    X13: `sweep.networks` and `memory` must equal X13's 5,101 and 1,798; the raw file has more rows over the limit,
    `raw_rows_over`, because it lists duplicates and series outside the catalog). `memory`: the count with copies of
    MinFill's plan is over LC_LIMIT_GB and the plan compiled. The split is by family and qubit count only:
    `gate`: random circuits (family RQC) of at most GO_FIT_QUBITS qubits, where the gate-order plan's count with
    copies (five state vectors, X19 `memory`) is at most 10 GB: a count by size, not that many runs;
    `simplify`: the QFT-type networks (WALL_QFT); `slice`: random circuits of more qubits. `by_qubits`: the `gate`
    part by qubit count."""
    raw = _rows("bl_sweep.csv")
    over = lambda r: bool(r["peak_copy_gb"]) and float(r["peak_copy_gb"]) > LC_LIMIT_GB
    cat = [r for r in _distinct_networks(raw) if r["catalog_family"] == "True" and (not r["error"] or "labels" in r["error"])]
    mem = [r for r in cat if not r["error"] and over(r)]
    q = lambda r: int(float(r["qubits"]))
    rqc = [r for r in mem if r["family"] == "RQC"]
    gate, slic = [r for r in rqc if q(r) <= GO_FIT_QUBITS], [r for r in rqc if q(r) > GO_FIT_QUBITS]
    qft = [r for r in mem if r["family"] in WALL_QFT]
    if len(gate) + len(slic) + len(qft) != len(mem):
        raise ValueError("a network over the memory limit is neither a random circuit nor QFT-type")
    parts = [("gate", f"random circuits of at most {GO_FIT_QUBITS} qubits", "contract in gate order: the state vector fits", gate),
             ("simplify", "QFT-type networks", "simplify first: they reduce to a number", qft),
             ("slice", f"random circuits of {min(q(r) for r in slic)} qubits or more", "need slicing", slic)]
    parts = [{"key": k, "label": label, "way": way, "n": len(d), "n_txt": f"{len(d):,}", "share": len(d) / len(mem),
              "share_txt": _pct(len(d) / len(mem), 0), "qubits_min": min(q(r) for r in d), "qubits_max": max(q(r) for r in d)}
             for k, label, way, d in parts]
    go_mem = {(r["mode"], r["qubits"]): r for r in _rows("bl_res_gate_order_memory.csv")}
    return _fig().write_doc("X20", "chart", {"title": "Behind the memory limit: which exact way opens which networks",
                                             "source": "results/bl_sweep.csv, bl_res_gate_order_memory.csv; src/notes/ext-bench-large.md (sections 1, 2 and S11)"}, {
        "sweep": {"networks": len(cat), "networks_txt": f"{len(cat):,}", "raw_rows_over": sum(over(r) for r in raw), "limit_gb": int(LC_LIMIT_GB)},
        "memory": len(mem), "memory_txt": f"{len(mem):,}",
        "parts": parts, "by_key": {p["key"]: p for p in parts},
        "qft": dict(Counter(r["family"] for r in qft)),
        "by_qubits": [{"qubits": k, "networks": n} for k, n in sorted(Counter(q(r) for r in gate).items())],
        "gate_fit": {"qubits": GO_FIT_QUBITS, "gb_txt": f"{float(go_mem[('hyper', str(GO_FIT_QUBITS))]['five_state_vectors_gb']):.0f}"},
    })


def X21():
    """The idea round on approximate contraction: hand-entered numbers (traces/ideas.py, notes/idea-facts.md).

    CPU checks on small networks and counts from the size tables, none timed on a GPU; the scripts are not in the
    repository. `fidelity`: the measured fidelity of the state built from a fraction of the slices, next to the fraction
    (its prediction). `rows_txt`: rows for the quoted relative error as a multiple of R, 1 / eta^2."""
    from . import ideas
    p, net = ideas.PROJECTION, ideas.FIDELITY_NETWORK
    frac = lambda m: f"1/{net['dim'] // m}"
    return _fig().write_doc("X21", "chart", {"title": "Idea round: what a random projection gives, and the exact alternatives",
                                             "source": "traces/ideas.py (hand-entered; notes/idea-facts.md). The scripts of the idea round's AI workers are not in the repository."}, {
        "label": "counts and CPU checks, not timed on a GPU",
        "projection": {**p, "dim_max_txt": f"{p['dim_max']:,}", "r_over_dim_txt": f"{p['r_over_dim_min']:g} to {p['r_over_dim_max']:g}"},
        "fidelity": {"network": net["name"], "qubits": net["qubits"], "dim": net["dim"], "dim_txt": f"{net['dim']:,}", "draws": net["draws"],
                     "points": [{"slices": m, "fraction": m / net["dim"], "fraction_txt": frac(m), "fidelity": f, "fidelity_txt": f"{f:.3f}"}
                                for m, f in ideas.FIDELITY],
                     "gaussian": [{"rows": m, "fidelity": f, "predicted": round(m / (m + net["dim"]), 4)} for m, f in ideas.FIDELITY_GAUSSIAN]},
        "simplify": ideas.SIMPLIFY, "half_precision": ideas.HALF_PRECISION, "low_rank": ideas.LOW_RANK,
        "ranking": [{"rank": i + 1, "idea": idea, "kind": kind, "status": status} for i, (idea, kind, status) in enumerate(ideas.RANKING)],
        "ranking_agreed": ideas.RANKING_AGREED,
    })


def X22():
    """The paper's circuits on our own plans (the open benchmark): what planning costs against one contraction.

    `planning`: the seven generators one after another, median over the circuits (bench_limits_best.csv, 10 s limits).
    `t_mf`: the MinFill plan's contraction time per circuit (bench_table.csv, hyperindex mode, the plans that ran):
    median and sum. `best`: best of seven against MinFill with the timings in hand (the same row of
    bench_limits_best.csv): share of the MinFill time saved and break-even contractions of the set.
    `contractions_per_planning_txt`: planning.median_s / t_mf.median_s, a ratio of two medians."""
    b = _one([r for r in _rows("bench_limits_best.csv") if float(r["anytime_limit"]) == 10.0])
    t = [float(r["mean"]) for r in _rows("bench_table.csv") if r["mode"] == "hyper" and r["generator"] == "mf" and r["timing_status"] == "ok"]
    planning, med = float(b["planning_all_s_median"]), statistics.median(t)
    if len(t) != int(b["circuits"]):
        raise ValueError("bench_table.csv and bench_limits_best.csv disagree on the circuits with a MinFill time")
    return _fig().write_doc("X22", "chart", {"title": "The paper's circuits, our own plans: planning against one contraction",
                                             "source": "results/bench_limits_best.csv, bench_table.csv; src/notes/ext-benchmark.md"}, {
        "circuits": len(t),
        "planning": {"median_s": planning, "median_txt": f"{planning:.1f}", "sum_txt": f"{float(b['planning_all_s_sum']):,.0f}"},
        "t_mf": {"median_s": round(med, 4), "median_txt": f"{med:.2f}", "median_ms_txt": f"{1e3 * med:.0f}", "sum_txt": f"{sum(t):.1f}"},
        "best": {"saving_pct_txt": f"{float(b['saving_pct']):.1f}", "break_even_txt": f"{float(b['break_even_repeats']):,.0f}",
                 "break_even_round_txt": f"{round(float(b['break_even_repeats']), -2):,.0f}",       # for "about 800"
                 "sum_txt": f"{float(b['sum_t_best']):.1f}"},
        "contractions_per_planning_txt": f"{planning / med:,.0f}",
    })


BUILDERS = {f.__name__: f for f in [X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12, X13, X14, X15, X16, X17, X18, X19, X20, X21, X22]}
