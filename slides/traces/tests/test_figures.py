"""Every number a slide reads from data/*.json is asserted here, and every data file must be
exactly what the builders produce now (so a stale trace can never reach the deck)."""
import json
import re
import runpy
import statistics

import pytest

from traces import figures

DATA = figures.DATA


def load(fid):
    return json.loads((DATA / f"{fid}.json").read_text())


@pytest.mark.parametrize("fid", sorted(figures.BUILDERS))
def test_data_file_is_current(fid):
    on_disk = load(fid)
    assert json.loads(json.dumps(figures.BUILDERS[fid]())) == on_disk


def test_F03_ring_table():                    # deck slides 1, 3, 6
    d = load("F03")
    assert [r["elim"] for r in d["table"]] == ["i", "j", "k", "l"]
    assert d["steps"][0]["fill"] == [["j", "l"]]
    assert [r["bag"] for r in d["table"]] == [3, 3, 2, 1]
    assert [r["cost"] for r in d["table"]] == [8, 8, 4, 2]
    assert d["total_cost"] == 22 and d["width"] == 2 and d["peak_size"] == 4


def test_F04_ring_trees():                    # deck slides 2, 14, 74, 76
    d = load("F04")
    assert d["trees"]["good"]["max_rank"] == 2 and d["trees"]["bad"]["max_rank"] == 4
    assert d["trees"]["good"]["cost"] == 20 and d["trees"]["bad"]["cost"] == 48
    assert d["best"] == {"max_rank": 2, "cost": 20}
    assert d["carving_width"] == 2 == d["max_degree"]


def test_F05_spectrum():                      # proposal slide 10; on no deck slide since the primer (notes/deviations.md)
    assert load("F05")["tw"] == {"tree": 1, "cycle": 2, "grid": 4, "clique": 5}


def test_F09_bowtie_graphs():                 # deck slide 15
    d = load("F09")
    assert d["hub_degree"] == 4 and d["hub_clique"] and d["index_tw"] == 3
    assert (d["best_elimination"]["width"], d["best_elimination"]["cost"]) == (3, 62)
    assert d["n_orders"] == 40320


def test_F10_tree_vs_list():                  # deck slide 15
    d = load("F10")
    assert (d["tree"]["max_rank"], d["tree"]["cost"]) == (2, 50) == tuple(d["tree_opt"].values())
    assert (d["list"]["max_rank"], d["list"]["cost"]) == (3, 58) == tuple(d["list_opt"].values())
    assert d["list"]["ranks"] == [2, 2, 3, 2, 1, 0]
    assert d["n_lists"] == 5040 and d["min_list_rank"] == 3
    assert d["carving_width"] == 4


def test_F11_catalog_small_cases():           # deck slide 13
    c = load("F11")["checks"]
    assert c == {"forest": 1, "cycle_9": 2, "K_7": 6, "K_3_5": 3, "grid_3": 3, "grid_4": 4, "Q_3": 3, "Q_4": 6}


def test_F17_cut_is_separator():              # deck slide 9
    d = load("F17")
    assert d["cut"] == ["p", "q"] and d["is_separator"]
    assert d["components"] == [["a", "b", "c", "d"], ["e"]]


def test_S05_counts():                         # deck slide 7
    d = load("S05")["named"]
    assert (d["circuit"]["tensors"], d["circuit"]["indices"]) == (33, 54)
    assert (d["circuit"]["trees_m"], d["circuit"]["trees_e"]) == (1.1, 44)      # 63!! = 1.1e44
    assert (d["circuit"]["orders_m"], d["circuit"]["orders_e"]) == (2.3, 71)    # 54! = 2.3e71
    assert (d["bowtie"]["trees_m"], d["bowtie"]["trees_e"]) == (1.0, 4)         # 11!! = 10395


def test_F06_ring_minfill():                   # deck slide 10
    d = load("F06_ring")
    assert d["width"] == 2 and [s["bag"] for s in d["steps"]] == [3, 3, 2, 1]
    assert len(d["steps"][0]["fill"]) == 1 and all(not s["fill"] for s in d["steps"][1:])


def test_F14_separator_tree():                 # deck slides 11, 33
    d = load("F14")
    assert [(l["own"], l["inherited"], l["bag"]) for l in d["levels"]] == [(7, 0, 7), (3, 7, 10), (3, 6, 9)]
    assert d["leaf_max_bag"] == 8 and d["width"] == 9


def test_S14_widths():                         # deck slide 16
    r = load("S14")["rows"]
    assert {k: (v["tw_G"], v["tw_LG"], v["cw_G"]) for k, v in r.items()} == {
        "ring": (2, 2, 2), "bowtie": (2, 3, 4), "grid2x3": (2, 3, 3), "grid3x3": (3, 5, 4)}
    for v in r.values():                       # the two easy bounds shown on the slide
        assert v["tw_LG"] >= v["max_degree"] - 1 and v["cw_G"] >= v["max_degree"]


def _deck_ranges():
    """First and last deck slide number of each file of deck/slides, in the build order of export/build_deck.py."""
    root = DATA.parent
    n, out = 0, {}
    for name in runpy.run_path(str(root / "export" / "build_deck.py"))["ORDER"]:
        k = len(re.findall(r"<section\b", (root / "deck" / "slides" / f"{name}.html").read_text()))
        out[name] = (n + 1, n + k)
        n += k
    return out


ACT_FILES = {"I": ["act1"], "II": ["act2"], "III": ["act3"], "DD1": ["dd1"], "DD2": ["dd2"], "DD3": ["dd3"], "DD4": ["dd4"],
             "IV": ["act4"], "R": ["repro", "beyond"], "V": ["act5"]}


def test_F00_arc():                            # deck slides 8, 79
    d = load("F00")
    assert [a["slides"] for a in d["acts"]] == [8, 8, 6, 6, 9, 4, 3, 6, 28, 3]
    # the ranges printed in the arc are the deck's own numbers; box R is the reproduction and the "beyond the paper" sections
    deck = _deck_ranges()
    assert {a["id"]: (a["first"], a["last"]) for a in d["acts"]} == {k: (deck[f[0]][0], deck[f[-1]][1]) for k, f in ACT_FILES.items()}
    assert deck["repro"] == (51, 59) and deck["beyond"] == (60, 78) and deck["act5"] == (79, 81) and deck["backup"] == (82, 89)
    assert d["total_slides"] == 81 == deck["act5"][1]                # every slide before the backups is in one box
    # minutes: the acts and deep dives as in the proposal; box R has none yet and shows its slide range alone
    by = {a["id"]: a for a in d["acts"]}
    assert d["total_minutes"] == 62 and by["R"]["minutes"] is None and by["R"]["meta"] == "slides 51–78"
    assert by["V"]["meta"] == "slides 79–81 · 4 min" and by["R"]["label"] == "REPRODUCTION" and by["DD2"]["label"] == "DEEP DIVE 2"
    assert [a["group"] for a in d["acts"]] == [1, 2, 3, 4, 4, 4, 4, 5, 6, 7]


def test_slide_numbers_in_comments_and_readme():
    """Slide numbers written outside the traces (file header comments, README) are the deck's own."""
    root = DATA.parent
    for name, (a, b) in _deck_ranges().items():
        if name != "backup":
            head = (root / "deck" / "slides" / f"{name}.html").read_text().split("-->")[0]
            assert f"deck slides {a}–{b}" in head, (name, head)
    a, b = _deck_ranges()["repro"]
    assert f"reproduction section follows (deck slides {a}–{b})" in (root / "deck" / "slides" / "act4.html").read_text()
    assert f"reproduction section (deck slides {a}–{b}): traces R1–R8" in (root / "README.md").read_text()
    a, b = _deck_ranges()["beyond"]
    assert f'"beyond the paper" section (deck slides {a}–{b}): traces X1–X19' in (root / "README.md").read_text()


def test_carving_width_dp_matches_enumeration():
    from traces import graphs as gr
    from traces.carving import carving_width_dp, tree_stats
    for T in (gr.ring_tn(), gr.bowtie_tn()):
        assert carving_width_dp(T) == min(tree_stats(T, t)["carving_width"] for t in figures.all_trees(T))


def test_S14_published_bounds_hold():          # deck slide 16, math anchor
    for v in load("S14")["rows"].values():
        D, tw, twl, cw = v["max_degree"], v["tw_G"], v["tw_LG"], v["cw_G"]
        assert max(D - 1, tw - 1) <= twl <= D * (tw + 1) - 1         # Harvey–Wood
        assert D <= cw <= twl + 1 <= 1.5 * cw                         # DDV Thm 4; vc <= 1.5 ec


# ---------------------------------------------------------------- deep dives 1-2

def test_F06_corners_first():                  # deck slide 23
    d = load("F06")
    assert sorted(d["first_elims"][:4]) == [0, 5, 30, 35] and d["first_fills"][:4] == [1, 1, 1, 1]
    assert d["width"] == 6


def test_F06_chordal_zero_fill():              # deck slide 24
    d = load("F06_chordal")
    assert d["is_chordal"] and d["total_fill"] == 0 and d["width"] == d["clique_number"] - 1 == 2


def test_F07_F08_minfill_grids():              # deck slides 25, 26
    d = load("F07")
    mf = dict(zip(d["L"], d["minfill"]))
    sw = dict(zip(d["L"], d["sweep"]))
    assert [mf[L][0] for L in (8, 12, 16, 20, 24)] == [10, 15, 21, 26, 32]
    assert [mf[L][1] for L in (8, 12, 16, 20, 24)] == [13.20, 18.35, 23.68, 29.29, 34.59]
    assert [sw[L][1] for L in (8, 12, 16, 20, 24)] == [14.70, 19.95, 24.83, 29.51, 34.06]
    assert d["first_L_minfill_costlier"] == 22 and mf[22] == [29, 32.12] and sw[22][1] == 31.79
    assert load("F08")["width"] == 13


def test_S25_ties_chain_cubic():               # deck slide 27
    d = load("S25")
    assert (d["tie_min"], d["tie_max"], d["tie_median"]) == (26, 30, 28)
    assert sum(d["tie_hist"]["count"]) == 40 and d["bags_max"] == 27 and d["n_steps"] == 400
    c = d["cubic"]
    assert (c["minfill_best"], c["minfill_median"], c["mindeg_median"]) == (56, 59.5, 62)
    assert c["nd"] == {"spectral": 57, "flowcutter": 64, "bfs": 67, "kl0": 78}


def test_P26_paper_table6_table7():            # deck slide 28
    d = load("P26")
    assert d["id"]["mf_ndcg"]["top1"] == 12.00 and d["id"]["opt_ndcg"]["top1"] == 60.00
    assert d["id"]["random"]["win"] == 70.16 and d["ood"]["mf_ndcg"]["top1"] == 8.06


def test_F15_corner_vs_middle():               # deck slides 29, 34
    p = load("F15")["panels"]
    assert (p["corner"]["size"], p["corner"]["sizes"]) == (2, [46, 1])
    assert (p["middle"]["size"], p["middle"]["sizes"]) == (7, [21, 21]) and p["middle"]["balanced_half"]


def test_F16_presets():                        # deck slides 30, 31
    d = load("F16")
    r = d["preset_reports"]
    assert not r["c"]["sep"]
    assert r["xy"]["sep"] and r["xy"]["min"] and r["xy"]["ah"]
    assert r["cd"]["min"] and not r["cd"]["b2"]
    assert r["efg"]["min"] and r["xyz"]["sep"] and not r["xyz"]["min"]
    assert d["min_ah"] == 2 and len(d["table"]) == 2 ** 11
    from traces import graphs as gr
    from traces.core import separator_report
    G = gr.separator_graph()
    for key, rep in d["table"].items():        # the browser only looks up; the table must equal Python
        py = separator_report(G, key)
        assert (rep["sep"], rep["min"], rep["b2"], rep["b3"]) == (py["separator"], py["minimal"], py["balanced_0.500"], py["balanced_0.667"])
    import networkx as nx
    for p in d["menger_paths"]:
        assert all(G.has_edge(a, b) for a, b in zip(p, p[1:]))
    assert not set(d["menger_paths"][0][1:-1]) & set(d["menger_paths"][1][1:-1])


def test_F12_separator_last_and_nd():          # deck slides 32, 33
    a = load("F12_sideA")
    assert a["side_a_fill_inside"] and a["width_A"] <= 7 and a["width"] == 7
    assert load("F12")["width"] == 9


def test_F13_balance_price():                  # deck slide 35
    d = load("F13")
    assert d["nd"] == [9, 21, 33, 45] and d["hybrid"] == d["sweep"] == [7, 15, 23, 31] and d["minfill"][3] == 41
    assert d["bisection32"] == {"max_rank": 40, "max_exp": 48}


def test_F18_F19_flowcutter():                 # deck slide 36
    d = load("F18")
    front = [(d["steps"][i]["size"], d["steps"][i]["small_side"]) for i in d["pareto"]]
    assert front == [(k, k * (k - 1) // 2) for k in range(2, 8)]
    assert load("F19")["circuit"]["front"] == [[3, 1], [5, 2], [6, 23]]


def test_S35_order_to_tree():                  # deck slides 37, 46
    d = load("S35")
    assert d["nd"]["width"] == d["alt"]["width"] == 3
    assert (d["nd"]["cost"], d["alt"]["cost"]) == (52, 72)
    assert (d["width3_orders"], d["width3_cost_min"], d["width3_cost_max"]) == (3168, 52, 72)


def test_SC_scorecard_rows():                  # deck slides 28, 37, 44
    r = load("SC")["rows"]
    assert (r["minfill"]["w7"], r["minfill"]["w20"], r["minfill"]["wc"]) == (8, 26, 10)
    assert (r["nd_fc"]["w7"], r["nd_fc"]["w20"], r["nd_fc"]["wc"]) == (9, 28, 13)



# ---------------------------------------------------------------- treewidth primer

def test_primer_star_two_orders():             # deck slide 4 (s03a)
    hub, leaves = load("PR1_hub"), load("PR1_leaves")
    assert hub["width"] == 6 and hub["steps"][0]["bag"] == 7 and hub["total_fill"] == 15
    assert leaves["width"] == 1 and all(s["bag"] <= 2 for s in leaves["steps"]) and leaves["total_fill"] == 0
    assert hub["tw_exact"] == leaves["tw_exact"] == 1


def test_primer_four_families_optimal():       # deck slide 5 (s03b): every shown order reaches the exact treewidth
    tree, cycle, grid, clique = load("PR2_tree"), load("PR2_cycle"), load("PR2_grid"), load("PR2_clique")
    assert [(d["width"], d["tw_exact"]) for d in (tree, cycle, grid, clique)] == [(1, 1), (2, 2), (3, 3), (4, 4)]


def test_S10_certificates():                   # deck slide 12
    d = load("S10")
    assert (d["clique"]["omega"], d["clique"]["tw"], d["clique"]["degeneracy"]) == (5, 4, 4)
    assert (d["grid"]["k"], d["grid"]["tw"], d["grid"]["omega"], d["grid"]["degeneracy"]) == (4, 4, 2, 2)


# ---------------------------------------------------------------- deep dives 3-4

def test_F20_girvan_newman():                  # deck slides 38-40
    d = load("F20")
    assert d["first_removed"] == ["A1", "B4"] and d["second_removed"] == ["A2", "B3"]
    assert d["best_modularity"] == 0.389 and d["best_partition"] == [["A0", "A1", "A2", "A3", "A4"], ["B0", "B1", "B2", "B3", "B4"]]
    assert (d["tree_max_rank"], d["tree_cost"], d["opt_max_rank"], d["opt_cost"]) == (6, 740, 4, 388)
    assert all("split_step" in n for n in d["tree"]["nodes"] if n["kind"] != "leaf")
    assert sorted(n["label"] for n in d["tree"]["nodes"] if n["kind"] == "leaf") == sorted(f"{s}{i}" for s in "AB" for i in range(5))


def test_F21_gn_vs_others():                   # deck slide 41
    r = load("F21")["rows"]
    assert r["ring"] == {"tensors": 4, "gn": [2, 4.32], "minfill": [2, 4.32], "nd": [2, 4.32], "opt": [2, 4.32]}
    assert r["two wheels"]["gn"] == [6, 9.53] and r["two wheels"]["minfill"] == [4, 8.64] and r["two wheels"]["opt"] == [4, 8.6]
    assert r["circuit"]["gn"] == [9, 13.67] and r["circuit"]["minfill"] == [8, 13.28] and r["circuit"]["nd"] == [12, 15.01]
    for row in r.values():                      # never better than the optimum where it is known
        if "opt" in row:
            assert all(row[k][0] >= row["opt"][0] for k in ("gn", "minfill", "nd"))


def test_F22_local_improvement_valid():        # deck slide 43: recompute every round and validate it
    import random
    from traces import graphs as gr
    from traces.td import improve_once, is_valid, td_from_order, width
    d = load("F22")
    assert [s["width"] for s in d["states"]] == [8, 8, 7, 7, 6, 6, 5] and d["final_width"] == d["tw"] == 5
    G = gr.grid(5)
    rng = random.Random(7)
    bags, T = td_from_order(G, sorted(G, key=lambda v: rng.random()))
    assert is_valid(G, bags, T) and width(bags) == 8
    while (r := improve_once(G, bags, T)) is not None:
        bags, T, _ = r
        assert is_valid(G, bags, T)
    assert width(bags) == 5


def test_td_roundtrip_order():
    from traces import graphs as gr
    from traces.fast_elim import eliminate_fast
    from traces.td import td_from_order, td_to_order, width
    G = gr.grid(6)
    order = [s["elim"] for s in eliminate_fast(G, rule="minfill", seed=0)["steps"]]
    bags, _ = td_from_order(G, order)
    o2 = td_to_order(G, list(bags.values()))
    assert eliminate_fast(G, order=o2, record_steps=False)["width"] <= width(bags)


def test_S42_S44_solver_runs():                # deck slides 42, 44 (measured by traces/run_solvers.py)
    s = load("S42")
    assert all(r["valid"] for r in s["runs"]) and len(s["runs"]) == 18 and s["minfill"] == 35 and s["n"] == 295
    for sv, best in s["best"].items():
        for b, w in best.items():
            assert w == min(r["width"] for r in s["runs"] if r["solver"] == sv and r["budget"] == int(b))
    t = load("S44")["rows"]
    assert t["tamaki"]["valid"] and t["jdrasil"]["valid"]
    assert (t["tamaki"]["best_width"], t["jdrasil"]["best_width"]) == (8, 9)
    assert t["jdrasil"]["tree_log2cost"] < t["tamaki"]["tree_log2cost"] < load("SC")["rows"]["minfill"]["tree_cost_c"]


# ---------------------------------------------------------------- Acts III-V, backups

def test_F01_F02_pipeline_and_map():           # deck slides 17, 18
    f = load("F01")
    assert (f["groups"], f["families"], f["family_groups_sum"], f["generators"]) == (225, 11, 225, 7)
    assert (f["features_initial"], f["features_discarded"]) == (18, 4)
    assert load("F02")["n"] == 7


def test_S21_equal_width_plans():              # deck slide 21
    d = load("S21")
    assert (d["max_rank"], d["n_same"], d["n_total"]) == (8, 193, 200)
    assert d["log2cost_range"] == [12.94, 13.69]
    p = d["plans"]
    assert p["cheapest"]["log2cost"] == 12.94 and p["costliest"]["log2cost"] == 13.69
    assert all(len(v["c"]) == v["n_steps"] for v in p.values())


def test_F23_plan_shapes():                    # deck slide 45
    p = load("F23")["plans"]
    assert {k: (v["max_rank"], v["log2cost"], v["depth"]) for k, v in p.items()} == {
        "MinFill": (8, 13.28, 10), "ND / FlowCutter": (12, 15.01, 7), "Girvan–Newman": (9, 13.67, 7), "Tamaki": (8, 13.02, 18)}
    for v in p.values():                        # one root-to-leaf path can never cost more than everything
        assert v["critical_path"] <= v["log2cost"]


def test_S46_S47_conversion_and_gemm():         # deck slides 46, 47
    s = load("S46")
    assert (s["n_orders"], s["n_trees"]) == (5040, 208)
    g = load("S47")
    assert (g["m"], g["n"], g["k"], g["c"], g["p"], g["d"]) == (3, 3, 5, 11, 6, 0.0)
    assert (g["M"], g["K"], g["N"]) == (8, 32, 8)


def test_S48_ranking_group():                  # deck slide 48
    import math
    d = load("S48")
    P = d["plans"]
    for v in P.values():
        assert v["y"] == round(math.log(1 + 2 ** (P["MinFill"]["log2cost"] - v["log2cost"])), 3)
    assert d["ideal"][0] == "Jdrasil" and d["mf_first"][0] == "MinFill"
    assert (d["ndcg3_by_width"], d["ndcg3_mf_first"]) == (0.959, 0.893)


def test_P49_P50_paper_values():               # deck slides 49, 50
    d = load("P49")
    assert d["id"]["opt_ndcg"]["top1"] == 60.0 and d["id"]["mf_ndcg"]["top1"] == 12.0
    assert d["ood"]["opt_ndcg"]["top1"] == 38.71 and d["transfer"]["opt_ndcg|Volta"]["top1"] == 64.0
    f = load("P50")
    assert (f["n_features"], f["n_discarded"]) == (18, 4)
    discarded = [x["name"] for b in f["blocks"] for x in b["features"] if x["status"] == "discarded"]
    assert discarded == ["max_cost", "log2_sum_flops", "topq_mean_cost", "avg_cost"]


def test_B5_bond_dimensions():                 # backup B5
    d = load("B5")
    assert all(r["D_exp"] == 3 for r in d["rows"])
    pw = [r["D_pow"] for r in d["rows"]]
    assert pw == sorted(pw) and pw[0] < pw[-1]


def test_S32_theory_numbers():                 # deck slide 34
    import math
    d, f15 = load("S32"), load("F15")
    assert (d["n"], d["sqrt_n"], d["tw"]) == (49, 7, 7)            # 7x7 grid: tw(L x L) = L
    assert d["middle_column"] == f15["panels"]["middle"]["size"] == d["sqrt_n"]
    assert d["middle_sides"] == f15["panels"]["middle"]["sizes"]
    assert d["lt_bound"] == round(2 * math.sqrt(2) * math.sqrt(49), 1)
    assert d["rs_sep"] == d["tw"] + 1 and d["rs_side"] == (d["n"] - d["rs_sep"]) // 2


def test_R1_setup_pins():                       # deck slide 51 (reproduction setup)
    d = load("R1")
    assert d["xgboost"] == "2.1.4" and d["xgboost_jll"] == "2.1.5"
    assert d["cupy"] == "cupy-cuda12x[ctk] 14.2.0" and d["driver"] == "535"
    assert d["authors_commit"] == "936630a" and d["julia"] == "1.9.1"
    assert "V100" in d["gpu_status"] and "phases 4, 4b" in d["gpu_status"]   # GPU results from phases 4 and 4b


def test_R2_table6_two_model_composition():     # deck slide 52
    doc = load("R2")
    assert float(doc["julia_max_diff_txt"]) >= max(r["julia_max_diff"] for r in doc["rows"].values())
    d = doc["rows"]
    assert (d["opt_ndcg"]["rounds_k1"], d["opt_ndcg"]["rounds_k3"]) == (1, 65)
    assert (d["opt_pair"]["rounds_k1"], d["opt_pair"]["rounds_k3"]) == (16, 14)
    for row in d.values():
        assert all(row["match"].values())                        # composed row == published row, all four metrics
        assert row["single_model_all_four"] == []                # no single model gives the row
        assert row["win_ours"][0] < row["paper"]["win"]          # win rate not reproduced
        assert row["julia_max_diff"] < 1e-6                      # Python and the authors' Julia code agree
        one, three = (row["models"][str(row[k])] for k in ("rounds_k1", "rounds_k3"))
        assert not (one["top3"] == row["paper"]["top3"] and one["regret3"] == row["paper"]["regret3"])


def test_R3_single_model_ranges():              # deck slide 53
    d = load("R3")
    k = d["by_key"]
    assert all(r["n_runs"] == 6 for r in d["rows"])
    assert k["opt_ndcg|id"]["top1_txt"] == "56–60" and k["opt_ndcg|id"]["top3_txt"] == "88–92"
    assert k["opt_pair|id"]["top1_txt"] == "44–60" and k["opt_ndcg|ood"]["top3_txt"] == "47–55"
    assert k["opt_ndcg|ood"]["top1_txt"] == "27–34" and k["opt_pair|ood"]["top3_txt"] == "45–58"
    assert d["rounds_range"] == [7, 158] and d["rounds_range_txt"] == "7–158" and d["fold_seeds"] == [1, 2, 42]
    assert d["mf_id_top1_txt"] == "12" and d["random_ood_top3_txt"] == "52.2" and d["pts_per_circuit_id"] == 4.0
    assert k["opt_ndcg|id"]["top1"][0] > 4 * d["ref"]["id"]["mf_first"]["top1"]   # ID: well ahead of MinFill first
    lo, hi = k["opt_ndcg|ood"]["top3"]
    assert lo < d["ref"]["ood"]["random"]["top3"] < hi                             # OOD Top-3 brackets random


def test_R4_not_reproduced():                   # deck slide 54
    d = load("R4")
    b = d["baselines"]
    assert (b["random|id"]["ours"]["top1"], b["random|id"]["paper"]["top1"]) == (16.13, 22.95)
    assert (b["mf_rand|id"]["ours"]["top3"], b["mf_rand|id"]["paper"]["top3"]) == (44.93, 28.0)
    assert b["mf_rand|id"]["ours"]["top1"] == b["mf_rand|id"]["paper"]["top1"] == 12.0
    assert d["stored_top1_txt"] == "84–97" and d["stored_circuits"] == 225
    assert (d["win_ndcg_id_txt"], d["win_ndcg_id_paper"]) == ("80", 92.0)


def test_R5_release_vs_paper():                 # deck slide 55
    d = load("R5")
    assert (d["mock_step_spearman_median"], d["mock_plans"]) == (0.93, 109)   # release-issues.md entry 1
    assert (d["big_dense_rank"], d["big_hyper_rank"], d["big_label_txt"]) == (55, 19, "1.10")   # entry 2
    assert d["big_dense_status"].startswith("skipped")             # dense form doesn't fit; the label exists anyway
    assert (d["copies"], d["copies_range_txt"]) == (17, "0.45–1.19")   # entry 4
    assert d["jdrasil_mf_features"] == 213                          # entry 11
    assert d["rqc_circuits"] == 82                                  # deviations.md, Phase 4 full run (RQC gate draws)


def test_R6_what_the_labels_track():            # deck slide 56
    d = load("R6")
    k = d["by_key"]
    assert (d["circuits"], d["plans"]) == (15, 109)
    assert (k["qxtns_mean"]["median_txt"], k["qxtns_mean"]["mean_txt"], k["qxtns_mean"]["ci_txt"]) == ("0.40", "0.28", "[0.11, 0.46]")
    assert k["decomp_indices_s"]["ci_txt"] == "[0.14, 0.64]" and k["release_mock_median_x_steps"]["mean_txt"] == "0.46"
    assert k["ome_mean"]["ci_txt"] == "[−0.42, 0.06]" and k["log2_flops_hyper"]["circuits"] == 14
    # the claims on the slide, at the strength of release-issues.md entry 3
    host_pos = [r for r in d["rows"] if r["group"] == "host" and r["lo"] > 0]
    assert {r["key"] for r in host_pos} == {"qxtns_mean", "decomp_indices_s", "decomp_data_s", "authors_mock_mean",
                                            "release_mock_median_x_steps"} and d["host_pos_n"] == 5
    assert d["host_pos_txt"] == "0.28–0.46" and d["gpu_txt"] == "−0.18 to −0.14"
    assert all(r["mean"] < 0 for r in d["rows"] if r["group"] == "gpu")
    assert all(r["lo"] <= 0 <= r["hi"] for r in d["rows"] if r["group"] == "compile")   # compilation: not supported
    assert all(r["lo"] <= r["mean"] <= r["hi"] for r in d["rows"])
    # the ceiling, twice: mean on the chart's 15 circuits (dashed line), median over all 223 (table row);
    # the slide prints all four figures with their statistic and circuit set
    assert (d["ceiling"]["mean_txt"], d["ceiling"]["median"]) == ("0.57", 0.62)
    assert (d["ceiling"]["circuits"], d["ceiling"]["median_txt"]) == (15, "0.62")
    assert d["ceiling_all"] == {"circuits": 223, "mean_txt": "0.57", "median_txt": "0.64"}
    assert d["ceiling"]["circuits"] == d["circuits"] and d["ceiling_all"]["median_txt"] == d["full"][3]["median_txt"]
    assert k["qxtns_mean"]["mean"] < d["ceiling"]["mean"] / 2 + 0.01      # "about half" of a re-measurement
    f = d["full"]
    assert [(r["circuits"], r["median_txt"], r["best_pct"]) for r in f] == [(221, "0.14", 20), (211, "0.04", 12), (221, "0.21", 38), (223, "0.64", 40)]
    assert d["their_hw"] == {"host": "AMD EPYC 7282", "gpu": "RTX A6000"}


def test_R7_time_breakdown():                   # deck slide 57
    d = load("R7")
    assert (d["circuits"], d["plans"]) == (17, 109) and sum(r["plans"] for r in d["rows"]) == 109
    for r in d["rows"]:
        assert abs(sum(r["shares"].values()) - 1) < 1e-3
        assert r["shares"]["indices"] + r["shares"]["data"] > 0.8 > r["shares"]["einsum"]   # bookkeeping dominates
    # one definition per number, the same as in src/notes/deviations.md (Phase 4b) and release-issues.md entry 3:
    # shares summed over a circuit's plans; ratios as the median over a circuit's plans; ranges over the 17 circuits
    assert d["share_txt"] == {"indices": "47–52", "data": "29–46", "einsum": "2–15", "rest": "0–5"}
    assert d["host_txt"] == "85–98"
    assert d["ome_txt"] == "0.6–10"
    assert (d["cpu_le_n"], d["cpu_le_txt"], d["cpu_gt_txt"]) == (15, "0.74–1.02", "2.8× and 7.6×")
    # the same quantities per plan are wider (quoted in the notes, not on the slide)
    assert d["share_plan_txt"] == {"indices": "43–54", "data": "29–47", "einsum": "1–17", "rest": "0–6"}
    assert (d["host_plan_txt"], d["ome_plan_txt"]) == ("83–99", "0.5–10")
    t = figures.BUILDERS["R7"].__globals__["_rows"]("p4q_timing.csv")       # recompute two rows from the CSV
    for short, circuit in (("DJ indep 130", "dj_indep_qiskit_130"), ("Pricing call 11", "pricingcall_nativegates_ibm_qiskit_opt3_11")):
        rr = [r for r in t if r["circuit"] == circuit]
        row = next(r for r in d["rows"] if r["short"] == short)
        ms = statistics.median(1e3 * float(r["qxtns_mean"]) / int(r["steps"]) for r in rr)
        assert row["ms_per_step_txt"] == f"{ms:.1f}" and abs(row["ms_per_step"] - ms) < 1e-3
        assert abs(row["cpu_over_gpu"] - statistics.median(float(r["cpu_qxtns_mean"]) / float(r["qxtns_mean"]) for r in rr)) < 1e-3
        assert abs(row["ome_over_run"] - statistics.median(float(r["ome_mean"]) / float(r["qxtns_mean"]) for r in rr)) < 1e-4
    by = {r["short"]: r for r in d["rows"]}
    assert (by["DJ indep 130"]["ms_per_step_txt"], by["Pricing call 11"]["ms_per_step_txt"]) == ("4.1", "0.6")   # not 4.2, 0.7
    assert all(r["cpu_over_gpu_txt"] == f"{r['cpu_over_gpu']:.2f}" for r in d["rows"])
    big = sorted(d["rows"], key=lambda r: r["steps"])[-2:]                 # the two largest networks
    assert {r["short"] for r in big} == {"Pricing call 23", "Pricing call 25"} and all(r["cpu_over_gpu"] > 2 for r in big)
    assert (d["split_under_2_36"], d["split_plans"], d["split_max_log2_txt"]) == (1379, 1463, "41.2")
    assert d["arith_ms_2_36_txt"] == "35" and d["run_s_txt"] == "0.1–14.6"
    assert d["ms_pricing_txt"] == "0.5–0.7" and d["ms_other_txt"] == "1.3–4.1"


def test_R8_identical_plans():                  # deck slide 58
    d = load("R8")
    assert (d["copies"], d["copy_circuits"], d["timeouts"], d["unexplained"]) == (17, 10, 12, 5)
    assert d["label_range_txt"] == "0.45–1.19" and len(d["labels"]) == 17
    assert (len(d["ours"]["hyper"]), len(d["ours"]["dense"]), d["ours_pairs"]) == (14, 13, 27)
    assert d["ours_range_txt"] == "0.96–1.01"                              # deviations.md: within 4% of MinFill
    assert abs(d["sigma"] - d["sigma_csv"]) < 5e-4 and d["sigma_txt"] == "0.097"   # recomputed sigma = the CSV's
    r = d["replicate"]
    assert (r["circuits"], r["median_txt"], r["mean_txt"], r["best_pct"], r["qasm_mean_txt"]) == (223, "0.64", "0.57", 40, "0.57")
    assert r["qasm_mean_txt"] == load("R6")["ceiling"]["mean_txt"]         # the dashed line on deck slide 56
    ex = d["example"]["rows"]
    assert [e["label_txt"] for e in ex] == ["1.00", "0.60", "0.83"] and [e["qxtns_s_txt"] for e in ex] == ["9.76", "9.85", "9.87"]


# ---- beyond the paper (deck slides 60–78, backups B7, B8): src/notes/ext-full-process.md, ext-cost-model.md, ext-benchmark.md, ext-residual-ranker.md, ext-bench-large.md ----

def test_X1_whole_process_costs():              # deck slides 60, 61
    d = load("X1")
    assert (d["circuits"], d["plans"], d["all_seven_circuits"]) == (224, 1438, 153)
    assert (d["seq"]["median_txt"], d["par"]["median_txt"], d["t_mf"]["median_txt"]) == ("32.9", "10.2", "0.114")
    g = d["generators"]
    assert [x["key"] for x in g] == ["mf", "minfill_mrs", "minfillbg_mrs", "gn", "fc", "jdrasil", "tamaki"]
    assert [x["median_txt"] for x in g] == ["0.07", "0.11", "0.42", "2.07", "10.04", "10.15", "10.21"]   # half up, as in the notes
    assert d["limit_s"] == 10 and d["at_limit"] == ["FlowCutter", "Jdrasil", "Tamaki"]
    # the bar adds the generators' medians; the figure at its end is the median circuit's total: they differ by under 0.3 s
    assert abs(sum(x["median_s"] for x in g) - d["seq"]["median_s"]) < 0.3
    o = d["oracle"]
    assert (o["saving_median_ms_txt"], o["saving_p90_ms_txt"], o["saving_max_ms_txt"]) == ("6.2", "140", "915")
    assert (o["rel_median_pct_txt"], o["total_pct_txt"], o["within_noise_pct_txt"]) == ("5.2", "21.8", "43")
    assert d["select_ms_txt"] == "8" and d["contractions_per_planning_txt"] == "290"
    assert abs(d["seq"]["median_s"] / d["t_mf"]["median_s"] - 290) < 5
    assert d["seq"]["median_s"] / d["oracle"]["saving_median_s"] > 5000      # why one circuit needs thousands of repeats


def test_X2_break_even():                       # deck slide 62
    d = load("X2")
    k = d["by_key"]
    assert [r["nstar_txt"] for r in d["rows"]] == ["782", "844", "1,012", "1,194", "1,292", "24", "76", "264"]
    seven = [r["nstar_total"] for r in d["rows"] if r["group"] == "seven"]
    assert seven == sorted(seven) and d["release_txt"] == "1,194–1,292"       # perfect pick < our ranker < flops < the release's models
    assert (d["within_small"], d["small_n"], d["circuits"]) == (0, 10, 224)   # no circuit breaks even within 10 repeats
    assert d["quickest"] == {"circuit": "RQC_3_7_46", "nstar_txt": "39", "t_mf_txt": "1.04", "t_best_txt": "0.12"}
    assert d["large_n"] == 1000 and (k["oracle"]["share_large_pct_txt"], k["ranker_ours_ndcg"]["share_large_pct_txt"]) == ("24", "18")
    assert (d["oracle"]["time_ratio_n1_txt"], d["oracle"]["nstar_median_txt"], d["ranker"]["nstar_median_txt"]) == ("86", "7,532", "10,635")
    assert d["pair_overhead_txt"] == "0.1–2" and k["pair_minfill_mrs_oracle"]["never_pct_txt"] == "50"
    assert d["whatif"] == {"scenarios": 5, "nstar_txt": "179–308", "overhead_txt": "2–10"}   # modelled, not measured
    # measured since, on the open benchmark's own plans (the fragment): 799 at 10 s, 335 at 1 s where the what-if assumed 262
    m = d["measured"]
    assert m == {"circuits": 229, "nstar_10s_txt": "799", "nstar_1s_txt": "335", "saving_10s_pct_txt": "24.5",
                 "saving_1s_pct_txt": "23.2", "assumed_1s_txt": "262"}
    assert int(m["nstar_1s_txt"]) > int(m["assumed_1s_txt"]) and load("X12")["rerun"]["nstar_1s_assumed_txt"] == m["assumed_1s_txt"]


def test_X3_saving_against_size():              # deck slide 63
    d = load("X3")
    assert d["circuits"] == 224 == len(d["points"]) == sum(b["circuits"] for b in d["bins"])
    assert [b["label"] for b in d["bins"]] == ["< 2^30", "2^30–2^33", "2^33–2^36", "2^36–2^39", "> 2^39"]
    assert [(b["lo"], b["hi"]) for b in d["bins"]] == [(None, 30), (30, 33), (33, 36), (36, 39), (39, None)]
    assert [b["circuits"] for b in d["bins"]] == [141, 28, 31, 21, 3]
    assert [b["rel_median_txt"] for b in d["bins"]] == ["3.2", "14.2", "24.0", "57.9", "87.9"]
    assert [b["nstar_median_txt"] for b in d["bins"]] == ["15,919", "2,436", "1,116", "287", "51"]
    for b in d["bins"]:                           # the bins' medians and counts follow from the plotted points
        ys = [y for x, y in d["points"] if (b["lo"] is None or x >= b["lo"]) and (b["hi"] is None or x < b["hi"])]
        assert len(ys) == b["circuits"] and abs(statistics.median(ys) - b["rel_median"]) < 1e-3
    assert all(0 <= y < 1 for _, y in d["points"]) and d["largest_log2_txt"] == "40.2"
    n = d["noise"]
    assert (n["equal_plans_pct_txt"], n["floor_pct_txt"], n["unclear_pct_txt"]) == ("1.6", "2", "4")
    assert float(n["equal_plans_pct_txt"]) / 100 < n["floor"] < n["unclear"]
    assert d["spearman"] == {"flops_txt": "0.53", "tensors_txt": "0.12"}
    assert d["big"] == {"from_log2": 36, "circuits": 24, "rel_txt": "58–88"} and d["arith_over_10_circuits"] == 39


def test_X4_pipeline_and_calibration():         # deck slide 64
    from traces.fig_beyond import TOY_H, TOY_W, pipeline
    d = load("X4")
    toy = d["toy"]
    assert (toy["host_end"], toy["pipeline"], toy["additive"]) == (18, 28, 41)
    # the recursion F_k = max(F_{k-1}, H_k) + w_k equals its closed form max_k (H_k + w_k + ... + w_n)
    closed = max(sum(TOY_H[:k + 1]) + sum(TOY_W[k:]) for k in range(len(TOY_H)))
    assert toy["pipeline"] == closed and max(sum(TOY_H), sum(TOY_W)) <= toy["pipeline"] <= toy["additive"]
    assert pipeline(TOY_H, [0] * len(TOY_H))[-1]["device"][1] == sum(TOY_H)      # a CPU backend: the sum of the steps
    assert [s["waits"] for s in toy["steps"]] == [False, False, False, True, True, True]
    c = d["calibration"]
    assert (c["seconds_txt"], c["steps"], c["quick_seconds_txt"], c["quick_steps"], c["quick_vs_full_pct_txt"]) == ("146", 945, "26", 347, "0.4–1.0")
    assert d["terms"] == 38
    # measured step by step (cm_pipeline.csv): the plain sum is 5.7% and 11.5% above the end-to-end time, the recursion 0.9% and 3.1%
    m = d["measured"]
    assert (m["hyper"]["plain_sum_pct_txt"], m["dense"]["plain_sum_pct_txt"]) == ("5.7", "11.5")
    assert (m["hyper"]["pipeline_pct_txt"], m["dense"]["pipeline_pct_txt"]) == ("0.9", "3.1")
    assert (m["hyper"]["plans"], m["dense"]["plans"], m["hyper"]["circuits"]) == (146, 145, 21)
    assert all(float(v["pipeline_pct_txt"]) < float(v["plain_sum_pct_txt"]) for v in m.values())
    assert d["env"]["cupy"] == "14.2.0" and "V100" in d["env"]["device"]


def test_X5_predicted_against_measured():       # deck slide 65
    d = load("X5")
    p = d["panels"]
    assert (p["dense"]["plans"], p["hyper"]["plans"]) == (302, 307) == (len(p["dense"]["points"]), len(p["hyper"]["points"]))
    assert (p["dense"]["median_txt"], p["hyper"]["median_txt"]) == ("3.7", "4.0")
    assert (p["dense"]["bias_txt"], p["hyper"]["bias_txt"]) == ("−3.6", "−4.0")
    assert (p["dense"]["within_10_txt"], p["hyper"]["within_10_txt"], d["within_pct"]) == ("99", "99", 10)
    for q in p.values():                          # the plotted points give the quoted errors
        err = [abs(pred / meas - 1) for meas, pred in q["points"]]
        assert abs(100 * statistics.median(err) - float(q["median_txt"])) < 0.1
        assert abs(100 * statistics.mean(e <= 0.10 for e in err) - float(q["within_10_txt"])) < 1
        assert all(d["axis"]["lo"] <= v <= d["axis"]["hi"] for pt in q["points"] for v in pt)
    assert (p["dense"]["full"]["median_txt"], p["hyper"]["full"]["median_txt"]) == ("11.7", "11.8")
    assert (p["dense"]["full"]["scaled_txt"], p["hyper"]["full"]["scaled_txt"]) == ("3.2", "2.8")
    assert (p["dense"]["full"]["plans"], p["hyper"]["full"]["plans"]) == (1503, 1009)
    # the full run's nodes (cm_nodes.csv: 1.1053 to 1.3323), as ext-cost-model.md has them
    assert d["slow_node"] == "DGX108" and d["rest_nodes"] == ["DGX107", "DGX109", "DGX110"]
    assert (d["rest_txt"], d["slow_txt"], d["slower_pct_txt"]) == ("1.11–1.12", "1.29–1.33", "11–33")


def test_X6_ranking_and_limits():               # deck slide 66
    d = load("X6")
    r = d["ranking"]
    cell = lambda s, m, who: (r[s][m][who]["spearman_txt"], r[s][m][who]["best_txt"], r[s][m][who]["regret_txt"])
    # 0.95: the median is 0.95499
    assert (cell("v100_full", "dense", "model"), cell("v100_full", "dense", "flops")) == (("0.95", "74", "0.7"), ("0.44", "25", "10.2"))
    assert (cell("v100_full", "hyper", "model"), cell("v100_full", "hyper", "flops")) == (("0.82", "61", "0.9"), ("0.20", "15", "7.1"))
    assert (cell("v100_same", "dense", "model"), cell("v100_same", "dense", "flops")) == (("0.96", "71", "0.5"), ("0.21", "22", "7.4"))
    assert (cell("v100_same", "hyper", "model"), cell("v100_same", "hyper", "flops")) == (("0.75", "57", "0.8"), ("0.04", "11", "3.4"))
    assert [r[s][m]["model"]["circuits"] for s in ("v100_full", "v100_same") for m in ("dense", "hyper")] == [221, 142, 45, 44]
    for s in r.values():                          # the slide's title: the model is ahead on every measure in every row
        for m in s.values():
            assert m["model"]["spearman"] > m["flops"]["spearman"]
            assert float(m["model"]["best_txt"]) > float(m["flops"]["best_txt"]) and float(m["model"]["regret_txt"]) < float(m["flops"]["regret_txt"])
    assert (r["v100_full"]["dense"]["model"]["spread_txt"], r["v100_full"]["hyper"]["model"]["spread_txt"]) == ("34", "13")
    assert (d["ceiling"]["dense"]["best_txt"], d["ceiling"]["hyper"]["best_txt"]) == ("95", "91")
    assert d["transfer"] == {"short_txt": "6–12", "long_txt": "10 and 36", "all_txt": "6–36"}
    assert (d["cpu"]["dense"]["median_txt"], d["cpu"]["dense"]["bias_txt"], d["cpu"]["hyper"]["median_txt"]) == ("17.4", "−17.4", "7.7")
    # slow kernels: the committed prices give 35–64 times at the two smallest axis counts of the slow mode
    assert d["slow_kernel"] == {"axes": [18, 20], "ratio_txt": "35–64", "cupy": "14.2.0", "device": "V100"}


def test_X7_benchmark_records():                # deck slide 67
    d = load("X7")
    assert [r["name"] for r in d["records"]] == ["network", "plan", "timing"]
    assert d["links"] == [{"from": "plan", "to": "network"}, {"from": "timing", "to": "plan"}]
    assert (d["networks"], d["families"], d["tensors_txt"], d["sample"]) == (254, 14, "24–29,499", 46)
    assert (d["plan_records"], d["distinct_plans"], d["timings"]) == (4130, 2334, 3741)
    assert (d["controls"], d["duplicates"], d["seed"]) == (614, 92, 42)
    assert d["tasks"] == {"reference": 12, "second": 3} and d["second_circuits"] == 42
    assert (d["gpu_hours_txt"], d["device"], d["mf_circuits"]) == ("8.8", "V100-SXM2-16GB", 229)
    # the dataset itself: one line per record in results/bench_v1 (the tables above are derived from it)
    v1 = DATA.parent.parent / "results" / "bench_v1"
    lines = lambda name: sum(1 for _ in open(v1 / name))
    assert (lines("networks.jsonl"), lines("plans.jsonl"), lines("timings.jsonl")) == (d["networks"], d["plan_records"], d["timings"])


def test_X8_noise_and_resolution():             # deck slide 68
    d = load("X8")
    lv = d["by_level"]
    assert [l["level"] for l in d["levels"]] == ["repeats", "controls", "identical", "sessions_speedup", "sessions"]
    assert [(l["median_txt"], l["p95_txt"]) for l in d["levels"]] == [("0.11", "0.36"), ("0.51", "2.7"), ("0.46", "2.5"), ("0.81", "3.8"), ("3.5", "8.7")]
    assert (lv["controls"]["pairs"], lv["controls"]["circuits"], lv["identical"]["pairs"], lv["sessions"]["pairs"]) == (813, 229, 92, 346)
    assert d["resolution_txt"] == "2.7" == lv["controls"]["p95_txt"] and abs(d["resolution"] - 0.0267) < 5e-4
    # the levels are ordered: repeats < one block < another session relative to MinFill < another session in absolute time
    assert lv["repeats"]["p95"] < lv["identical"]["p95"] <= lv["controls"]["p95"] < lv["sessions_speedup"]["p95"] < lv["sessions"]["p95"]
    r = d["resolved"]
    assert (r["from_mf"], r["with_mf"], r["from_second"], r["circuits"]) == (159, 229, 60, 253)
    assert (r["pairs"], r["pairs_resolved"], r["pairs_pct_txt"], r["spread_pct_txt"]) == (7279, 4332, "60", "27")
    assert 0.2 < r["from_second"] / r["circuits"] < 0.3                 # "a quarter of the circuits"
    v = d["vs_release"]
    assert (v["pairs"], v["rel_median_txt"], v["rel_p95_txt"]) == (538, "1.00", "6.6")
    assert (v["slow_node"], v["slow_node_pct_txt"], v["rest_pct_txt"]) == ("DGX108", "22", "2–4")


def test_X9_time_limits():                      # deck slide 69
    d = load("X9")
    k = d["by_key"]
    assert d["networks"] == 254 and d["limits"] == ["10 s", "1 s", "0.1 s"] and len(d["rows"]) == 9
    for r in d["rows"]:
        assert r["fallback"] + r["no_plan"] + r["same"] + r["differs"] == r["networks"] == 254
    assert (k["fc_1s"]["same"], k["fc_1s"]["differs"], k["fc_1s"]["total_pct_txt"]) == (226, 28, "+1")
    assert (k["fc_100ms"]["same"], k["fc_100ms"]["fallback"], k["fc_100ms"]["total_pct_txt"]) == (127, 2, "+10")
    assert (k["tamaki_1s"]["same"], k["tamaki_1s"]["too_large"], k["tamaki_1s"]["total_pct_txt"]) == (48, 82, "+36")
    assert (k["jdrasil_1s"]["same"], k["jdrasil_1s"]["fallback"], k["jdrasil_1s"]["total_pct_txt"]) == (67, 5, "+17")
    assert (k["tamaki_100ms"]["fallback"], k["jdrasil_100ms"]["fallback"], k["jdrasil_100ms"]["no_plan"]) == (236, 253, 1)
    assert [k[f"{s}_10s"]["too_large"] for s in ("fc", "tamaki", "jdrasil")] == [15, 21, 9]
    assert [k[f"{s}_10s"]["total_pct_txt"] for s in ("fc", "tamaki", "jdrasil")] == ["", "", ""]      # the reference rows
    b = d["best"]
    assert [(x["limit_txt"], x["saving_pct_txt"], x["break_even_txt"], x["planning_median_txt"]) for x in b] == [
        ("10 s", "24.5", "799", "32.1"), ("1 s", "23.2", "335", "5.6"), ("0.1 s", "21.5", "305", "2.9")]
    assert all(x["circuits"] == 229 for x in b)


def test_X10_picks_against_the_noise_floor():   # deck slide 70
    d = load("X10")
    k = d["by_key"]
    assert d["circuits"] == 250 and d["resolution_txt"] == load("X8")["resolution_txt"]
    cell = lambda key: (k[key]["within_txt"], k[key]["regret_txt"])
    assert (cell("flops|cv"), cell("cm|cv")) == (("50.4", "4.71"), ("97.2", "0.37"))
    assert (cell("paper_ndcg|cv"), cell("paper_ndcg|lofo")) == (("68.0", "3.21"), ("55.6", "15.1"))
    assert (cell("res_order|cv"), cell("res_order|lofo")) == (("98.0", "0.28"), ("96.4", "0.35"))
    assert (d["ceiling"]["within_txt"], d["ceiling"]["regret_txt"]) == ("98.1", "0.30")
    # the slide's claims: the cost function is within a point of the ceiling; the learned correction moves 6 picks of 250;
    # the paper-kind ranker on an unseen family has more regret than the flop count
    assert d["ceiling"]["within"] - k["cm|cv"]["within"] < 0.01
    p = d["paired"]
    assert p["residual_vs_cm"] == {"circuits": {"faster": 4, "slower": 2, "differ": 6}, "families": {"faster": 2, "slower": 4, "differ": 6}}
    assert p["cm_vs_flops"] == {"faster": 120, "slower": 2, "differ": 122}
    assert float(k["paper_ndcg|lofo"]["regret_txt"]) > float(k["flops|cv"]["regret_txt"]) > float(k["paper_ndcg|cv"]["regret_txt"])


def test_X11_total_time_by_contractions():      # deck slide 71
    d = load("X11")
    k = d["by_key"]
    assert d["ns"] == [1, 10, 100, 1000, 10000] and d["circuits"] == 229
    txt = lambda key: [p["txt"] for p in k[key]["points"]]
    assert txt("fc1") == ["3.51", "1.36", "0.87", "0.82", "0.81"]
    assert txt("gate") == ["1.00", "0.95", "0.84", "0.82", "0.81"]
    assert txt("all7") == ["87.6", "18.6", "2.75", "0.96", "0.78"]
    assert txt("bound") == ["0.96", "0.85", "0.79", "0.76", "0.76"]
    # the cells the slide's table marks as the best realisable choice, row by row (none at one contraction: MinFill alone)
    assert d["best"] == ["minfill", "gate", "gate", "fc1", "all7"]
    assert d["all7_first_n"] == 10000 and d["all7_first_log10"] == 4
    for s in d["series"]:                         # the bound is below every realisable strategy; intervals contain the ratio
        for p, b in zip(s["points"], k["bound"]["points"]):
            assert p["lo"] <= p["ratio"] <= p["hi"] and (not s["realisable"] or b["ratio"] <= p["ratio"])
    assert d["selector"] == {"n": 100, "cv_txt": "0.84", "lofo_txt": "0.91", "gate_cv_txt": "0.84", "gate_lofo_txt": "0.85", "everywhere_txt": "0.87"}


def test_X12_recipe_by_size():                  # deck slide 72
    d = load("X12")
    assert d["circuits"] == 229 == sum(b["circuits"] for b in d["bins"])
    assert [(b["lo"], b["hi"], b["circuits"]) for b in d["bins"]] == [(None, 30, 145), (30, 33, 27), (33, 36, 33), (36, 39, 21), (39, None, 3)]
    assert [(b["fc1"]["saving_txt"], b["fc1"]["nstar_txt"]) for b in d["bins"]] == [("1.5", "600"), ("17.1", "45"), ("16.2", "27"), ("38.7", "7.9"), ("87.7", "1.4")]
    assert [(b["all7"]["saving_txt"], b["all7"]["nstar_txt"]) for b in d["bins"]] == [("5.3", "5,737"), ("32.2", "760"), ("17.9", "696"), ("47.6", "263"), ("88.0", "43")]
    assert d["fc1"] == {"saving_txt": "19.1", "nstar_txt": "32", "planning_median_txt": "1.06", "slower_pct_txt": "3.9"}
    assert d["all7"] == {"saving_txt": "24.2", "nstar_txt": "835", "planning_median_txt": "32.1", "slower_pct_txt": "0.9"}
    assert (d["kept_pct_txt"], d["overhead_pct_txt"], d["select_s_txt"]) == ("79", "3", "0.24")
    assert d["gate"] == {"n": 100, "nstar_txt": "14", "saving_txt": "18.5", "threshold_log2": 29, "threshold_range": [29, 30], "run_pct_txt": "39"}
    assert d["rerun"] == {"saving_txt": "24.5", "saving_before_txt": "21.8", "nstar_txt": "799", "nstar_before_txt": "782",
                          "nstar_1s_txt": "335", "nstar_1s_assumed_txt": "262", "circuits": 229, "circuits_before": 224}
    # the rerun is the benchmark's own best of seven (deck slide 69), and the earlier figures are those of deck slides 61, 62
    assert d["rerun"]["nstar_txt"] == load("X9")["best"][0]["break_even_txt"] and d["rerun"]["saving_txt"] == load("X9")["best"][0]["saving_pct_txt"]
    assert d["rerun"]["nstar_before_txt"] == load("X2")["by_key"]["oracle"]["nstar_txt"] and d["rerun"]["saving_before_txt"] == load("X1")["oracle"]["total_pct_txt"]


# ---- larger circuits (deck slides 73–78, backups B7 and B8): src/notes/ext-bench-large.md ----

def test_X13_larger_circuits_range_and_reference_set():       # deck slides 73, 74, 78
    d = load("X13")
    assert [(s["key"], s["n"]) for s in d["steps"]] == [("swept", 5101), ("fits", 2915), ("fits_1s", 373), ("arithmetic", 328), ("reference", 49)]
    assert d["by_step"]["swept"]["n_txt"] == "5,101" and d["sweep"] == {"families": 14, "memory": 1798, "memory_txt": "1,798", "labels": 388}
    assert d["sweep"]["memory"] + d["sweep"]["labels"] + d["by_step"]["fits"]["n"] == d["by_step"]["swept"]["n"]     # every swept network is one of the three
    r = d["reference"]
    assert (r["circuits"], r["families"], r["grids"]) == (49, {"RQC": 47, "Random": 2}, 21)
    assert (r["t_mf_min_txt"], r["t_mf_max_txt"], r["t_mf_sum_txt"], r["no_saving"]) == ("1.1", "7.7", "118.9", 12)
    assert r["quartiles"] == {"q25_txt": "4", "median_txt": "66", "q75_txt": "87"}
    assert [(g["key"], g["networks"]) for g in r["fastest_by"]] == [("fc", 13), ("mf", 12), ("jdrasil", 9), ("tamaki", 9), ("minfillbg_mrs", 5), ("gn", 1)]
    assert sum(g["networks"] for g in r["fastest_by"]) == r["circuits"]
    # the strategy table of the notes (S3), Girvan–Newman counted at 30 s
    cols = lambda s: (s["time_sum_txt"], s["saved_sum_txt"], s["saved_median_txt"], s["breakeven_set_txt"], s["within_1"], s["within_10"], s["never"])
    assert {s["key"]: cols(s) for s in d["strategies"]} == {
        "best7": ("63.6", "47", "66", "51", 0, 0, 12), "best7_1s": ("66.8", "44", "55", "29", 0, 12, 12),
        "model7": ("63.6", "46", "66", "53", 0, 0, 12), "flops7": ("71.3", "40", "66", "62", 0, 0, 13),
        "mf_fc1": ("91.4", "23", "0", "1.85", 13, 18, 30), "mf_fc1_model": ("91.4", "23", "0", "3.1", 9, 18, 30)}
    assert [s["key"] for s in d["strategies"]] == ["best7", "best7_1s", "model7", "flops7", "mf_fc1", "mf_fc1_model"]     # the row order of the slide's table
    b = d["by_strategy"]
    assert (b["best7"]["planning_median_txt"], b["best7_1s"]["planning_median_txt"], b["mf_fc1"]["planning_median_txt"]) == ("64.4", "37.7", "1.26")
    assert (b["best7"]["planning_sum_txt"], b["mf_fc1"]["planning_sum_txt"], b["model7"]["failed_picks"]) == ("2,859", "68", 1)
    assert all(s["circuits"] == 49 and s["never"] + s["faster"] == 49 for s in d["strategies"])
    # Girvan–Newman: 30 s is our choice; as it ran (300 s) the planning more than doubles
    assert d["gn"] == {"limit_s": 30, "as_run_s": 300, "best7_breakeven_txt": "129", "best7_1s_breakeven_txt": "111", "planning_sum_txt": "7,153"}
    assert d["session"] == {"tasks": 8, "gpu_hours_txt": "9.7", "device": "V100-SXM2-16GB", "nodes": ["DGX106", "DGX109", "DGX110"]}
    # the dataset: one network record per network of the size list, of which the reference set is a part
    lines = sum(1 for _ in open(DATA.parent.parent / "results" / "bench_large_v1" / "networks.jsonl"))
    assert lines == 117 >= r["circuits"]


def test_X14_break_even_per_network():                         # deck slide 74
    d, x13 = load("X14"), load("X13")["by_strategy"]
    assert d["circuits"] == 49 and [s["key"] for s in d["series"]] == ["best7", "best7_1s", "mf_fc1"]
    b = d["by_key"]
    assert [(s["with_saving"], s["never"], s["min_txt"], s["median_txt"], s["max_txt"], s["set_txt"]) for s in d["series"]] == [
        (37, 12, "10.9", "34", "1,036", "51"), (37, 12, "2.6", "15.3", "205", "29"), (19, 30, "0.31", "0.80", "15.0", "1.85")]
    for s in d["series"]:
        assert s["values"] == sorted(s["values"]) and len(s["values"]) == s["with_saving"] and s["with_saving"] + s["never"] == d["circuits"]
        assert d["axis"]["lo"] < s["values"][0] and s["values"][-1] < d["axis"]["hi"]            # every point is inside the chart
        # the per-network counts are the table's, and the set's break-even is the same number as on the table
        assert (s["within_1"], s["within_10"], s["never"], s["set_txt"]) == (x13[s["key"]]["within_1"], x13[s["key"]]["within_10"], x13[s["key"]]["never"], x13[s["key"]]["breakeven_set_txt"])
    assert b["best7"]["within_10"] == 0 and b["best7_1s"]["within_10"] == 12 and b["mf_fc1"]["within_1"] == 13


def test_X15_saving_by_network_size():                         # deck slide 75
    d = load("X15")
    pts = d["points"]
    assert d["sets"] == {"reference": 49, "added": 40} and len(pts) == 89 and len({p["circuit"] for p in pts}) == 89
    # (FlowCutter at 1 s is not among the best of seven at 10 s limits: on a few networks its 1 s plan is the faster one)
    assert all(0 <= p["mf_fc1"] <= 1 and 0 <= p["best7"] <= 1 and 0 < p["t_mf"] < d["axis"]["t_max"] for p in pts)
    assert all(p["wide"] == (p["tensors"] <= d["split"]) for p in pts) and (d["split"], d["split_txt"]) == (2000, "2,000")
    assert sum(p["wide"] for p in pts if p["set"] == "reference") == 25
    w, deep = d["by_size"]["wide"], d["by_size"]["deep"]
    assert (w["circuits"], deep["circuits"], w["qubits_txt"], deep["qubits_txt"]) == (25, 24, "20 to 100", "16 to 24")
    cell = lambda g, k: (g[k]["saved_txt"], g[k]["breakeven_txt"])
    assert [cell(w, k) for k in ("best7", "best7_1s", "mf_fc1")] == [("74", "34"), ("68", "14.2"), ("62", "0.92")]
    assert [cell(deep, k) for k in ("best7", "best7_1s", "mf_fc1")] == [("30", "77"), ("29", "49"), ("0.1", "349")]
    assert (w["mf_fc1"]["within_1"], w["mf_fc1"]["within_10"], w["mf_fc1"]["never"], deep["mf_fc1"]["within_10"], deep["mf_fc1"]["never"]) == (13, 18, 7, 0, 23)
    # the split the slide shows: by qubits, at the boundary of the gate-order result (X19); no reference network has 23 qubits
    sm, lg, x19 = d["by_qubits"]["small"], d["by_qubits"]["large"], load("X19")
    assert d["qubit_split"] == {"below": 22, "above": 24, "added_small": 22} == {**x19["crossover"], "added_small": 22}
    assert all(p["small"] == (p["qubits"] <= 22) for p in pts) and not any(p["qubits"] == 23 for p in pts if p["set"] == "reference")
    assert (sm["circuits"], lg["circuits"], sm["qubits_txt"], lg["qubits_txt"]) == (29, 20, "16 to 22", "24 to 100")
    assert (sm["circuits"], lg["circuits"]) == (x19["small"]["networks"], x19["large"]["networks"])
    assert [cell(lg, k) for k in ("best7", "best7_1s", "mf_fc1")] == [("77", "28"), ("73", "10.3"), ("68", "0.77")]
    assert [cell(sm, k) for k in ("best7", "best7_1s", "mf_fc1")] == [("32", "79"), ("30", "51"), ("1", "29")]
    assert (lg["mf_fc1"]["within_1"], lg["mf_fc1"]["within_10"], lg["mf_fc1"]["never"], sm["mf_fc1"]["within_10"], sm["mf_fc1"]["never"]) == (13, 17, 3, 1, 27)
    assert (sm["best7"]["never"], lg["best7"]["never"], sm["best7"]["t_mf_sum_txt"], lg["best7"]["t_mf_sum_txt"]) == (11, 1, "80.1", "38.7")
    # the two halves add up to the reference set's row (deck slide 74), in either split
    x13 = load("X13")
    assert w["mf_fc1"]["never"] + deep["mf_fc1"]["never"] == x13["by_strategy"]["mf_fc1"]["never"] == sm["mf_fc1"]["never"] + lg["mf_fc1"]["never"]
    assert sm["best7"]["never"] + lg["best7"]["never"] == x13["reference"]["no_saving"]
    assert abs(float(w["best7"]["t_mf_sum_txt"]) + float(deep["best7"]["t_mf_sum_txt"]) - float(x13["reference"]["t_mf_sum_txt"])) < 0.11
    assert abs(float(sm["best7"]["t_mf_sum_txt"]) + float(lg["best7"]["t_mf_sum_txt"]) - float(x13["reference"]["t_mf_sum_txt"])) < 0.11
    # the additions, kept apart, and both together
    a, c = d["added"], d["combined"]
    assert (a["best7"]["circuits"], a["best7"]["saved_sum_txt"], a["best7"]["breakeven_set_txt"], a["best7_1s"]["breakeven_set_txt"]) == (40, "35", "89", "40")
    assert (a["mf_fc1"]["saved_sum_txt"], a["mf_fc1"]["breakeven_set_txt"], a["mf_fc1"]["within_1"], a["mf_fc1"]["within_10"]) == ("15", "3.8", 0, 17)
    assert (c["circuits"], c["t_mf_sum_txt"], c["best7"]["saved_sum_txt"], c["best7"]["breakeven_set_txt"], c["best7_1s"]["breakeven_set_txt"]) == (89, "191.5", "42", "63", "33")
    assert (c["mf_fc1"]["saved_sum_txt"], c["mf_fc1"]["breakeven_set_txt"], c["mf_fc1"]["within_1"], c["mf_fc1"]["within_10"], c["mf_fc1"]["never"]) == ("20", "2.4", 13, 35, 53)
    assert c["gn_as_run_breakeven_txt"] == "154" and c["best7"]["never"] == 23


def test_X16_cost_model_on_larger_circuits():                  # deck slide 77
    d = load("X16")
    assert d["plans"] == 366 == len(d["points"]) and d["classes"] == {"small": 216, "large": 128, "tamaki": 22}
    assert all(d["axis"]["lo"] < m < d["axis"]["hi"] and d["axis"]["lo"] < p < d["axis"]["hi"] for m, p, _ in d["points"])
    # the points are the plans the bias table counts: large-step plans per generator
    g = d["bias"]["by_key"]
    assert d["classes"]["large"] + d["classes"]["tamaki"] == sum(x["plans"] for x in d["bias"]["generators"]) == 150
    assert {k: (v["plans"], v["low_txt"]) for k, v in g.items()} == {
        "mf": (56, "8.9"), "minfill_mrs": (14, "10.9"), "minfillbg_mrs": (9, "8.4"), "gn": (3, "7.1"), "fc": (14, "10.6"), "jdrasil": (32, "9.0"), "tamaki": (22, "36.3")}
    assert (d["bias"]["large_plans"], d["bias"]["large_txt"], d["bias"]["others_range_txt"]) == (173, "10.0", "7–11")     # 173: with the extension's 23
    # Tamaki's large-step plans lie below the diagonal: the median of predicted / measured − 1 is the table's
    tam = [p / m - 1 for m, p, c in d["points"] if c == "tamaki"]
    assert abs(statistics.median(tam) + 0.363) < 0.001 and max(tam) < 0
    assert d["picks"] == {"circuits": 49, "minfill_txt": "118.9", "oracle_txt": "63.60", "model_txt": "63.61", "flops_txt": "71.3", "failed_picks": 1}
    assert d["ranking"] == {"networks": 37, "spread_median_txt": "5.3", "same_best_pct_txt": "92", "regret_model_txt": "0.1", "regret_flops_txt": "15"}
    assert d["memory"] == {"edge_lo": 11, "edge_hi": 13, "others_ran": 16, "others_oom": 8, "others": 24, "extension_oom": 4,
                           "below_ran": 429, "below_oom": 0, "minfill_ran": 136, "minfill_oom": 0}
    assert d["predicted"] == {"circuits": 49, "same_best": 46}
    # the same sums as on deck slide 74
    x13 = load("X13")["by_strategy"]
    assert (d["picks"]["oracle_txt"], d["picks"]["model_txt"]) == (x13["best7"]["time_sum_txt2"], x13["model7"]["time_sum_txt2"])


def test_X17_gate_draws():                                     # backup B7; deck slide 75
    d = load("X17")
    assert (d["networks"], d["seeds"], d["compared"], d["same_best"], d["holds"], d["over_memory"], d["spread_max_txt"]) == (12, [42, 1, 2], 11, 11, 9, 2, "1.56")
    assert d["moved"] == ["2×9, depth 303", "2×9, depth 417"]
    rows = {r["base"]: r for r in d["rows"]}
    assert [x["saving"] for x in (r["draws"][0] for r in d["rows"])] == sorted(r["draws"][0]["saving"] for r in d["rows"])     # sorted by the reference draw's saving
    top = rows["RQC_5_5_42"]
    assert top["label"] == "5×5, depth 42" and [(x["seed"], x["best_name"], x["t_mf_txt"], x["saving_txt"]) for x in top["draws"]] == [
        (42, "FlowCutter", "3.49", "93"), (1, "FlowCutter", "3.33", "92"), (2, "FlowCutter", "3.32", "92")]
    assert [x["fits"] for x in rows["RQC_4_5_133"]["draws"]] == [True, False, False] and [x["fits"] for x in rows["RQC_2_11_318"]["draws"]] == [True, False, True]
    assert all(r["draws"][0]["fits"] for r in d["rows"])            # the reference draw's MinFill plan always ran
    # a network's best generator, where MinFill's plan fits, is one name
    assert all(len({x["best"] for x in r["draws"] if x["fits"]}) == 1 for r in d["rows"])
    s = d["set"]
    assert (s["best7"]["circuits"], s["best7"]["saved_sum_txt"], s["best7"]["breakeven_set_txt"], s["best7_1s"]["breakeven_set_txt"], s["mf_fc1"]["breakeven_set_txt"], s["mf_fc1"]["within_1"]) == (21, "46", "44", "20", "1.57", 6)


def test_X18_extension_cotengra_search():                      # backup B8
    d = load("X18")
    assert d["label"] == "extension: cotengra search" and d["networks"] == 49
    o = d["by_key"]
    assert (o["flops"]["fit"], o["flops"]["ran"], o["flops"]["faster"], o["flops"]["slower"], o["flops"]["trials_median"]) == (30, 28, 14, 9, 6)
    assert (o["seconds"]["fit"], o["seconds"]["ran"], o["seconds"]["faster"], o["seconds"]["slower"], o["seconds"]["trials_median"]) == (30, 29, 17, 7, 5)
    assert (o["flops"]["sum_txt"], o["flops"]["best7_sum_txt"], o["seconds"]["sum_txt"], o["seconds"]["best7_sum_txt"]) == ("12.1", "17.8", "15.9", "24.4")
    assert (o["flops"]["planning_median_txt"], o["seconds"]["planning_median_txt"], d["best7_planning_median_txt"]) == ("71.9", "72.3", "64.4")
    assert d["neither"] == 14 and d["trials_median_all"] == [5] and d["frontier"] == {"networks": 42, "only": 7}
    # the search was given the seven's planning time: the same median as on deck slide 78
    assert d["best7_planning_median_txt"] == load("X13")["by_strategy"]["best7"]["planning_median_txt"]


def test_size_dependence_on_the_last_slide():                  # deck slide 78
    """The two columns of the section's last slide are the numbers of the slides they summarise."""
    x12, x13, x9 = load("X12"), load("X13"), load("X9")
    assert (x12["rerun"]["nstar_txt"], x12["rerun"]["nstar_1s_txt"], x12["fc1"]["nstar_txt"], x12["gate"]["nstar_txt"]) == ("799", "335", "32", "14")
    assert x12["rerun"]["nstar_1s_txt"] == x9["best"][1]["break_even_txt"]
    b = x13["by_strategy"]
    assert (b["best7"]["breakeven_set_txt"], b["best7_1s"]["breakeven_set_txt"], b["mf_fc1_model"]["breakeven_set_txt"], b["mf_fc1_model"]["within_1"]) == ("51", "29", "3.1", 9)
    # larger circuits break even sooner by more than a factor of ten, for the seven and for the pair
    assert float(x12["rerun"]["nstar_txt"]) / b["best7"]["breakeven_set"] > 10 and float(x12["fc1"]["nstar_txt"]) / b["mf_fc1_model"]["breakeven_set"] > 10


def test_larger_circuit_slides_say_among_the_seven():          # deck slides 74–76, 78, 79, 8
    """After the gate-order result: the savings of lc2, lc3 and bx8 are among the seven generators' plans, lc3 is split by
    qubits, the gate-order slide follows lc3 and says that it is another session, and the roadmap title is the earlier one."""
    slides = DATA.parent / "deck" / "slides"
    flat = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s))
    html = (slides / "beyond.html").read_text()
    ids = re.findall(r'<section id="(\w+)"', html)
    assert ids[ids.index("lc1"):] == ["lc1", "lc2", "lc3", "lcg", "lc4", "bx8"]
    sec = {i: flat(s) for i, s in zip(ids, re.split(r'<section id="\w+"', html)[1:])}
    title = {i: flat(re.search(r"<h2>(.*?)</h2>", s, re.S).group(1)) for i, s in zip(ids, re.split(r'<section id="\w+"', html)[1:])}
    assert title["lc2"].startswith("Among the paper's seven generators") and "no plan of the seven that fits" in sec["lc2"]
    assert title["lc3"].startswith("Among the seven generators") and "pays at once" not in title["lc3"] and "by qubits" in sec["lc3"]
    assert "X15:by_qubits.large.best7.saved_txt" in html and "X15:by_size" not in html             # the split by tensors is in the notes only
    assert "no generator returns" in title["lcg"] and "Another session than the tables around it" in sec["lcg"] and "Not established" in sec["lcg"]
    assert "the paper's seven generators" in sec["bx8"] and "in another session" in sec["bx8"] and "What gate order changes" in sec["bx8"]
    # the numbers these slides bind: gate order in session g1, the tables around it in the reference session s1
    x19, x13 = load("X19"), load("X13")
    assert (x19["small"]["gate_fastest"], x19["small"]["networks"], x19["large"]["seven_fastest"], x19["large"]["networks"]) == (24, 29, 19, 20)
    assert (x19["by_strategy"]["mf_gate"]["saved_txt"], x19["by_strategy"]["best7"]["saved_txt"], x19["by_strategy"]["best7_gate"]["saved_txt"]) == ("54", "46", "74")
    assert (x19["reference"]["saved_txt"], x19["reference"]["t_mf_sum_txt"]) == (x13["by_strategy"]["best7"]["saved_sum_txt"], x13["reference"]["t_mf_sum_txt"]) == ("47", "118.9")
    act5, act1 = flat((slides / "act5.html").read_text()), (slides / "act1.html").read_text()
    assert "the pool can miss the best plan" in act5 and "PROPOSED WORDING" not in act5 + act1
    assert "<h2>Roadmap: from a cost problem to a learned ranker</h2>" in act1


def test_X19_gate_order_plan():                                # deck slides 76, 78, 79; the progress deck
    d = load("X19")
    assert d["label"] == "extra baseline: gate-order plan"                      # kept apart from the seven generators in every table
    nets = d["networks"]
    assert len(nets) == 49 and [n["qubits"] for n in nets] == sorted(n["qubits"] for n in nets)
    c = d["counts"]
    assert (c["networks"], c["gate_ran"], c["not_fit"], c["gate_fastest"], c["seven_fastest"], c["tie"], c["gate_faster_than_mf"]) == (49, 39, 10, 25, 22, 2, 36)
    assert (c["t_mf_min_txt"], c["t_mf_max_txt"], c["with_gate_both_modes_sum_txt"]) == ("1.1", "7.7", "24.0")
    # the per-network rows give the summary table's counts
    by = lambda k: sum(n["fastest"] == k for n in nets)
    assert (by("gate"), by("seven") + by("seven_only"), by("tie"), by("seven_only")) == (c["gate_fastest"], c["seven_fastest"], c["tie"], c["not_fit"])
    assert all((n["gate"] is None) == (n["fastest"] == "seven_only") for n in nets)
    assert all(n["gate"] < n["best7"] for n in nets if n["fastest"] == "gate") and all(n["best7"] <= n["mf"] * 1.0001 for n in nets)
    assert sum(n["gate"] < n["mf"] for n in nets if n["gate"] is not None) == c["gate_faster_than_mf"]
    assert d["axis"]["lo"] <= min(n["best7"] for n in nets) and max(n["gate"] or 0 for n in nets) <= d["axis"]["hi"]
    # by qubits: the boundary is between 22 and 24
    assert [(b["bin"], b["networks"], b["gate_fastest"], b["seven_fastest"], b["tie"], b["ratio_median_txt"]) for b in d["by_qubits"]] == [
        ("16 to 18", 11, 9, 0, 2, "0.94"), ("19 to 22", 18, 15, 3, 0, "0.36"), ("24, 25", 9, 1, 8, 0, "6.7"), ("27, 28", 1, 0, 1, 0, "49"),
        ("30 to 36", 5, 0, 5, 0, ""), ("over 36", 5, 0, 5, 0, "")]
    assert d["small"] == {"networks": 29, "gate_ran": 29, "gate_fastest": 24, "seven_fastest": 3, "tie": 2}
    assert d["large"] == {"networks": 20, "gate_ran": 10, "gate_fastest": 1, "seven_fastest": 19, "tie": 0, "not_fit": 10}
    assert d["crossover"] == {"below": 22, "above": 24}
    assert sum(n["qubits"] <= 22 for n in nets) == d["small"]["networks"] and sum(n["fastest"] == "gate" for n in nets if n["qubits"] <= 22) == 24
    # strategies, one session (g1); the reference session's 47% is another session's number
    cols = lambda s: (s["time_sum_txt"], s["saved_txt"], s["planning_sum_txt"], s["breakeven_set_txt"], s["never"])
    assert {s["key"]: cols(s) for s in d["strategies"]} == {
        "minfill": ("122.3", "0", "17.1", "never", 0), "best7": ("66.3", "46", "2,859", "51", 12),
        "mf_gate": ("56.7", "54", "17.2", "under 0.01", 13), "mf_gate_model": ("56.8", "54", "17.2", "under 0.01", 13),
        "best7_gate": ("31.4", "74", "2,860", "31", 0), "gate_order": ("50.0", "53", "0.07", "0", 3)}
    assert d["by_strategy"]["gate_order"]["circuits"] == c["gate_ran"] and d["by_strategy"]["gate_order"]["t_mf_sum_txt"] == "105.7"
    assert d["by_strategy"]["mf_gate_model"]["slower"] == 1
    assert d["reference"] == {"session": "s1", "saved_txt": "47", "breakeven_set_txt": "51", "t_mf_sum_txt": "118.9", "time_sum_txt": "63.6"}
    assert d["reference"]["saved_txt"] == load("X13")["by_strategy"]["best7"]["saved_sum_txt"]
    assert d["planning"] == {"median_ms_txt": "1.0", "max_ms_txt": "3.6", "sum_s_txt": "0.07"}
    e = d["example"]
    assert (e["name"], e["qubits"], e["mf_txt"], e["best7_txt"], e["gate_txt"], e["gate_dense_txt"], e["best7_generator"]) == ("RQC 4x5, depth 258", 20, "7.63", "3.37", "0.85", "0.58", "Tamaki")
    assert (e["mf_over_gate_txt"], e["best7_over_gate_txt"]) == ("9.0", "4.0")
    # frontier networks, at the standard limits: a plan runs on 26 of 42 instead of 16
    assert d["frontier"] == {"networks": 42, "gate_ran": 17, "gate_only": 10, "none_ran": 16, "any_ran": 26, "seven_ran": 16}
    assert d["session"] == {"id": "g1", "tasks": 4, "nodes": ["DGX101", "DGX103", "DGX104"], "load_min_txt": "18", "load_max_txt": "30", "gpu_hours_txt": "2.53"}
    # the cost function on the gate-order plan: level with the session's own calibration up to 22 qubits, low beyond
    m = {(r["mode"], r["qubits"]): (r["plans"], r["stored_txt"], r["session_txt"]) for r in d["model"]["rows"]}
    assert m[("hyper", "16 to 18")] == (11, "−24", "+1") and m[("hyper", "19 to 22")] == (24, "−24", "−2")
    assert m[("hyper", "24, 25")] == (16, "−36", "−42") and m[("dense", "24, 25")] == (16, "−60", "−62") and m[("dense", "27, 28")] == (1, "−61", "−64")
    assert d["model"]["low"] == {"min_txt": "36", "max_txt": "62"}
    assert d["memory"] == {"gb_27_txt": "5.0", "gb_28_txt": "10.0", "attempted": 108, "ran": 108}


# ---- the progress deck (deck/progress.html): traces X20–X22 and the slides' own numbers ----

def test_X20_behind_the_memory_limit():        # progress slides 8, 11, 12; backup B3
    d = load("X20")
    assert d["sweep"] == {"networks": 5101, "networks_txt": "5,101", "raw_rows_over": 1975, "limit_gb": 13}
    assert d["memory"] == 1798 == load("X13")["sweep"]["memory"] and d["memory_txt"] == "1,798"     # the count of the talk deck
    assert [(p["key"], p["n"], p["n_txt"], p["share_txt"]) for p in d["parts"]] == [
        ("gate", 1486, "1,486", "83"), ("simplify", 30, "30", "2"), ("slice", 282, "282", "16")]
    assert sum(p["n"] for p in d["parts"]) == d["memory"] and d["by_key"] == {p["key"]: p for p in d["parts"]}
    assert all(abs(p["share"] - p["n"] / d["memory"]) < 1e-12 for p in d["parts"])
    # the three groups are split by family and qubits: no random circuit has 29 qubits, so the two sides don't meet
    g, s = d["by_key"]["gate"], d["by_key"]["slice"]
    assert (g["qubits_min"], g["qubits_max"], s["qubits_min"], s["qubits_max"]) == (16, 28, 30, 144)
    assert g["label"] == "random circuits of at most 28 qubits" and s["label"] == "random circuits of 30 qubits or more"
    assert d["qft"] == {"QFT": 13, "QFT_IQFT": 11, "QFT_qasm": 6} and sum(d["qft"].values()) == d["by_key"]["simplify"]["n"]
    assert [(r["qubits"], r["networks"]) for r in d["by_qubits"]] == [(16, 13), (18, 244), (20, 566), (21, 242), (22, 211), (24, 154), (25, 20), (27, 20), (28, 16)]
    assert sum(r["networks"] for r in d["by_qubits"]) == g["n"]
    # "fits" is a count by size: five state vectors at 28 qubits, the number the gate-order run measured
    assert d["gate_fit"] == {"qubits": 28, "gb_txt": "10"} and float(load("X19")["memory"]["gb_28_txt"]) == 10.0 < d["sweep"]["limit_gb"]


def test_X21_idea_round_is_hand_entered():     # progress slides 10, 11; backup B4
    from traces import ideas
    d = load("X21")
    assert d["label"] == "counts and CPU checks, not timed on a GPU"
    assert "hand-entered" in d["meta"]["source"] and "not in the repository" in d["meta"]["source"]
    f = d["fidelity"]
    assert (f["network"], f["qubits"], f["dim"], f["draws"]) == ("RQC 3x4, depth 32", 12, 4096, 8) and f["dim"] == 2 ** f["qubits"]
    assert [(p["slices"], p["fraction_txt"], p["fidelity_txt"]) for p in f["points"]] == [
        (64, "1/64", "0.015"), (256, "1/16", "0.061"), (1024, "1/4", "0.252"), (2048, "1/2", "0.499")]
    assert [(p["slices"], p["fidelity"]) for p in f["points"]] == list(ideas.FIDELITY)
    # the slide's message, "a fraction f of the work gives fidelity f": every point within 3% of its fraction
    assert all(p["fraction"] == p["slices"] / f["dim"] and abs(p["fidelity"] / p["fraction"] - 1) < 0.03 for p in f["points"])
    assert all(abs(g["predicted"] - g["rows"] / (g["rows"] + f["dim"])) < 5e-4 and abs(g["fidelity"] - g["predicted"]) < 0.003 for g in f["gaussian"])
    p = d["projection"]
    assert (p["cuts"], p["dim_min"], p["dim_max_txt"], p["r_over_dim_txt"], p["eta_pct"], p["rows_over_r"], p["slices_pct"]) == (9, 16, "65,536", "0.5 to 7", 10, 100, 99)
    assert p["rows_over_r"] == round(1 / (p["eta_pct"] / 100) ** 2)                  # rows = R / eta^2
    assert d["simplify"]["networks"] == load("X20")["by_key"]["simplify"]["n"] and d["simplify"]["families"] == load("X20")["qft"]
    assert (d["simplify"]["max_cpu_s"], d["simplify"]["over_labels_too"]) == (3.2, 4)
    h, lr = d["half_precision"], d["low_rank"]
    assert (h["rqc_networks"], h["rqc_within"], h["error_lo"], h["error_hi"], h["error_worst"]) == (12, 11, "1.6e-4", "2.5e-3", "7.9e-3")
    assert (lr["bond"], lr["bond_full"], lr["fidelity"], lr["numbers_over_state_vector"]) == (128, 256, 0.895, 8)
    assert [(r["rank"], r["kind"]) for r in d["ranking"]] == [(1, "exact"), (2, "exact"), (3, "exact"), (4, "approximate"), (5, "exact"),
                                                              (6, "approximate"), (7, "approximate")]
    assert [r["idea"].split()[0] for r in d["ranking"]] == ["The", "Value-aware", "Slicing,", "A", "Exact", "Half-precision", "Low-rank"]
    assert d["ranking_agreed"] == 3 and all(r["kind"] == "exact" for r in d["ranking"][:3])


def test_X22_paper_circuits_own_plans():       # progress slides 4, 7, 12
    d = load("X22")
    assert d["circuits"] == 229 == load("X9")["best"][0]["circuits"]
    assert (d["planning"]["median_txt"], d["planning"]["sum_txt"]) == ("32.1", "9,808") and abs(d["planning"]["median_s"] - 32.0991) < 1e-4
    assert d["t_mf"] == {"median_s": 0.1037, "median_txt": "0.10", "median_ms_txt": "104", "sum_txt": "50.0"}
    assert d["best"] == {"saving_pct_txt": "24.5", "break_even_txt": "799", "break_even_round_txt": "800", "sum_txt": "37.8"}
    # our own plans, not the release's (32.9 s, 782): the same numbers as the talk deck's re-run
    x12 = load("X12")["rerun"]
    assert (d["best"]["break_even_txt"], d["best"]["saving_pct_txt"]) == (x12["nstar_txt"], x12["saving_txt"])
    assert d["contractions_per_planning_txt"] == "309" and round(d["planning"]["median_s"] / d["t_mf"]["median_s"]) in (309, 310)
    # break-even of the set from the sums: planning over the time saved per contraction of every circuit
    assert abs(float(d["planning"]["sum_txt"].replace(",", "")) / (float(d["t_mf"]["sum_txt"]) - float(d["best"]["sum_txt"])) - 799) < 15


def _progress_slides():
    """id -> (the slide without its speaker notes, the notes) for deck/slides/progress.html, in order."""
    html = (DATA.parent / "deck" / "slides" / "progress.html").read_text()
    out = {}
    for s in re.split(r"(?=<section\b)", html)[1:]:
        body, _, notes = s.partition('<aside class="notes">')
        out[re.search(r'<section[^>]*\bid="([^"]+)"', s).group(1)] = (body, notes.split("</aside>")[0].strip())
    return out


def _bound(trace_path):
    fid, path = trace_path.split(":", 1)
    v = load(fid)
    for k in path.split("."):
        v = v[int(k)] if isinstance(v, list) else v[k]
    return v


PROGRESS_SHOWN = {          # every value bound on a progress slide, as the slide shows it
    "p01": {},
    "p02": {"R7:host_txt": "85–98"},
    "p03": {"X7:networks": 254, "X7:timings": 3741, "X4:calibration.seconds_txt": "146"},
    "p04": {"X22:planning.median_txt": "32.1", "X22:t_mf.median_txt": "0.10", "X22:best.saving_pct_txt": "24.5", "X22:best.break_even_txt": "799"},
    "p05": {"X5:panels.hyper.median_txt": "4.0", "X10:rows.3.within_txt": "97.2", "X10:ceiling.within_txt": "98.1"},
    "p06": {"X12:kept_pct_txt": "79", "X12:overhead_pct_txt": "3", "X12:fc1.nstar_txt": "32", "X12:all7.nstar_txt": "835"},
    "p07": {"X19:counts.networks": 49, "X19:counts.t_mf_min_txt": "1.1", "X19:counts.t_mf_max_txt": "7.7", "X19:by_strategy.best7.saved_txt": "46",
            "X19:by_strategy.best7.breakeven_set_txt": "51", "X22:best.break_even_txt": "799", "X19:by_strategy.best7.never": 12, "X13:gn.limit_s": 30},
    "p08": {"X19:planning.median_ms_txt": "1.0", "X19:example.best7_over_gate_txt": "4.0", "X19:example.mf_over_gate_txt": "9.0", "X20:gate_fit.qubits": 28},
    "p09": {"X19:crossover.below": 22, "X19:crossover.above": 24, "X19:small.gate_fastest": 24, "X19:small.networks": 29,
            "X19:large.seven_fastest": 19, "X19:large.networks": 20, "X19:by_strategy.mf_gate.saved_txt": "54", "X19:by_strategy.best7.saved_txt": "46"},
    "p10": {"X21:label": "counts and CPU checks, not timed on a GPU", "X21:projection.eta_pct": 10, "X21:projection.rows_over_r": 100},
    "p11": {"X21:label": "counts and CPU checks, not timed on a GPU", "X20:by_key.gate.share_txt": "83", "X19:frontier.gate_ran": 17, "X19:frontier.gate_only": 10},
    "p12": {"X22:best.break_even_round_txt": "800", "X12:fc1.nstar_txt": "32", "X19:crossover.below": 22, "X20:by_key.slice.qubits_min": 30},
    "pb1": {"X8:by_level.controls.median_txt": "0.51", "X8:by_level.controls.p95_txt": "2.7", "X8:by_level.sessions.median_txt": "3.5",
            "X8:by_level.sessions.p95_txt": "8.7", "X8:resolution_txt": "2.7"},
    "pb2": {**{f"X19:model.rows.{i}.{k}": v for i, row in enumerate([
                ("hyperindex", "16 to 18", 11, "−24", "+1"), ("hyperindex", "19 to 22", 24, "−24", "−2"), ("hyperindex", "24, 25", 16, "−36", "−42"),
                ("hyperindex", "27, 28", 5, "−45", "−51"), ("dense", "16 to 18", 11, "−17", "+12"), ("dense", "19 to 22", 24, "−50", "−37"),
                ("dense", "24, 25", 16, "−60", "−62"), ("dense", "27, 28", 1, "−61", "−64")])
               for k, v in zip(("mode_name", "qubits", "plans", "stored_txt", "session_txt"), row)},
            "X19:crossover.below": 22, "X19:crossover.above": 24, "X19:model.low.min_txt": "36", "X19:model.low.max_txt": "62",
            "X16:bias.by_key.mf.low_txt": "8.9", "X16:bias.by_key.tamaki.low_txt": "36.3"},
    "pb3": {"X16:memory.edge_hi": 13, "X16:memory.edge_lo": 11, "X16:memory.minfill_ran": 136, "X16:memory.minfill_oom": 0, "X16:memory.below_ran": 429,
            "X16:memory.below_oom": 0, "X16:memory.others_ran": 16, "X16:memory.others_oom": 8, "X19:memory.gb_28_txt": "10.0", "X19:memory.ran": 108,
            "X20:sweep.limit_gb": 13, "X20:gate_fit.qubits": 28},
}
PROGRESS_BARS = {           # the bars of the two bar figures: (seconds, text) in the order drawn
    "p04": [(32.0991, "32.1"), (0.1037, "0.10")],
    "p07": [(2859, "2,859"), (122.3, "122.3"), (66.3, "66.3")],
}


def test_progress_deck_numbers_and_form():
    """The progress deck: 12 slides and 4 backups; every shown number is a trace value with the text asserted here."""
    slides = _progress_slides()
    assert list(slides) == [f"p{i:02d}" for i in range(1, 13)] + ["pb1", "pb2", "pb3", "pb4"]
    root = DATA.parent
    js = "".join(f.read_text() for f in sorted((root / "deck" / "js" / "figs").glob("*.js")))
    for sid, (body, notes) in slides.items():
        shown = {b: _bound(b) for b in re.findall(r'data-bind="([^"]+)"', body)}
        if sid == "pb4":                                   # the ranking table: the rows of X21, asserted in test_X21
            rows = {f"X21:ranking.{i}.{k}": r[k] for i, r in enumerate(load("X21")["ranking"]) for k in ("rank", "idea", "kind", "status")}
            assert shown == {**rows, "X21:label": load("X21")["label"], "X21:ranking_agreed": 3}
        else:
            assert shown == PROGRESS_SHOWN[sid], sid
        assert notes or sid == "p01", sid                                            # what to say is in the notes
        assert len(re.findall(r"<li\b", body.split('class="pg-lines"')[-1].split("</ul>")[0])) <= 3 or sid == "p12", sid
        for fig, fid in re.findall(r'data-fig="([^"]+)"\s+data-trace="([^"]+)"', body):
            assert f"Figs.{fig} = " in js and (DATA / f"{fid}.json").exists(), (sid, fig)
        bars = re.search(r'data-bars="([^"]+)"', body)
        if bars:
            fid = re.search(r'data-trace="([^"]+)"', body).group(1)
            got = []
            for bar in bars.group(1).split(";"):
                label, seconds, txt, _cls = [x.strip() for x in bar.split("|")]
                assert all(_bound(f"{fid}:{p}") is not None for p in re.findall(r"\{([^}]+)\}", label))
                got.append((_bound(f"{fid}:{seconds}"), _bound(f"{fid}:{txt}")))
            assert [t for _, t in got] == [t for _, t in PROGRESS_BARS[sid]], sid
            assert all(abs(a - b) <= 0.05 + 2e-4 * b for (a, _), (b, _) in zip(got, PROGRESS_BARS[sid])), sid
    assert set(PROGRESS_BARS) == {s for s, (b, _) in slides.items() if "data-bars" in b}
    # slides 10 and 11 and the ranking carry the label; the timed exception is on slide 11
    assert all('data-bind="X21:label"' in slides[s][0] for s in ("p10", "p11", "pb4"))
    assert "at the standard limits" in re.sub(r"\s+", " ", slides["p11"][0]) and "Tamaki" in slides["p11"][1]
    # one session for slides 7 to 9: the gate-order session's numbers, the reference session only in the notes
    x19 = load("X19")
    assert x19["by_strategy"]["best7"]["saved_txt"] == "46" != x19["reference"]["saved_txt"] == "47"
    assert "47" not in re.sub(r"<[^>]+>", "", slides["p07"][0] + slides["p09"][0]) and "47%" in slides["p07"][1]
    assert "oracle" in slides["p04"][0]                                              # said where "best of seven" first appears
    assert "Girvan–Newman is counted with a" in slides["p07"][0] and "our choice" in re.sub(r"\s+", " ", slides["p07"][0])
    # the deck is built next to the talk deck, with its own title
    decks = runpy.run_path(str(root / "export" / "build_deck.py"))["DECKS"]
    assert list(decks) == ["progress"] and decks["progress"][0] == ["progress"]
