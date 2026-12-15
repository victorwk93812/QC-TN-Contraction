"""The residual model on the cost model's errors and the choice of generators (`qctn.rank.residual`,
`qctn.rank.select`). CPU only; the table checks read committed CSVs."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qctn import cost
from qctn.builders import ghz, qft
from qctn.cost.steps import program_steps
from qctn.execute import compile_plan, leaf_arrays
from qctn.features import plan_features
from qctn.plans import qxtools as qx
from qctn.plans.generators import to_authors_plan
from qctn.rank import residual as R
from qctn.rank import select as S
from qctn.tn import build

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))


def network(circuit):
    tn = build(circuit)
    arrays = leaf_arrays(circuit, tn)
    lg = qx.line_graph(tn)
    steps = qx.order_to_contraction_plan(qx.min_fill(lg)[1], lg)
    return tn, arrays, lg, steps


def packed(prog, library="cupy"):
    uniq: dict = {}
    idx = [uniq.setdefault(s, len(uniq)) for s in program_steps(prog, library)]
    return list(uniq), idx


# ------------------------------------------------------------------------------------------------ inputs

@pytest.mark.parametrize("cal", ["v100_a", "cpu8_a"])
def test_every_term_of_a_calibration_has_a_group(cal):
    model = cost.load(RES / f"cm_cal_{cal}.json")
    for term in list(model.host) + list(model.device):
        assert R.term_group(term) in R.GROUPS, term
    assert R.term_group("es.matmul:copy") == "copy_fix" and R.term_group("copy:el") == "copy_el"
    assert R.term_group("copy:el_wide") == "copy_wide" and R.term_group("bgemm:flops") == "gemm_flops"
    assert R.term_group("es.mul:after_blas") == "after_blas" and R.term_group("gemm:thin_el") == "thin"


@pytest.mark.parametrize("hyper", [False, True])
def test_cost_inputs_describe_the_prediction(hyper):
    model = cost.load(RES / "cm_cal_v100_a.json")
    circ = qft(6)
    tn, arrays, _, steps = network(circ)
    prog = compile_plan(tn, steps, hyper=hyper, arrays=arrays)
    f = R.cost_inputs(model, *packed(prog))
    pred = model.steps(prog)
    assert f["cm"] == pytest.approx(pred.seconds) and f["cm_add"] == pytest.approx(pred.additive)
    assert sum(f[f"sh_{g}"] for g in R.GROUPS) == pytest.approx(1.0)  # the groups hold all of the additive time
    assert sum(f[f"rt_{r}"] for r in R.ROUTES) == pytest.approx(1.0)
    assert f["steps"] == len(prog.ops) and f["log2_flops"] == pytest.approx(math.log2(prog.flops))
    assert f["extrap"] == 0.0 and 0 < f["top1"] <= f["top5pct"] <= 1
    assert f["cm"] <= f["cm_add"] and 0 <= f["overlap"] < 1
    assert set(R.COST_FEATURES) - {"log2_cm"} <= set(f)


def test_extrapolated_share_counts_steps_beyond_the_grid():
    from qctn.cost.steps import make_step

    model = cost.load(RES / "cm_cal_v100_a.json")
    small = make_step("tensordot", (0, 1), (1, 2), {0: 2, 1: 2, 2: 2})
    big = make_step("tensordot", tuple(range(14)), tuple(range(7, 34)), {k: 2 for k in range(34)})  # B: 2^27 elements
    f = R.cost_inputs(model, [small, big], [0, 1, 0])
    assert 0.9 < f["extrap"] <= 1.0 and f["unique_steps"] == 2 and f["steps"] == 3
    assert R.cost_inputs(model, [small], [0, 0])["extrap"] == 0.0


def test_paper_inputs_are_the_release_features_of_the_plan():
    circ = qft(5)
    tn, _, _, steps = network(circ)
    ours, ref = R.paper_inputs(tn, steps), plan_features(to_authors_plan(tn, steps, "x"))
    assert ours.keys() == ref.keys()
    for k in ref:
        assert ours[k] == pytest.approx(ref[k], nan_ok=True), k


# ------------------------------------------------------------------------------------------------ metrics, splits

def test_rank_metrics_with_and_without_the_resolution():
    m = R.rank_metrics([1.0, 1.02, 2.0], [0.3, 0.1, 0.9], resolution=0.027)
    assert m["same_best"] == 0 and m["tie_best"] == 1
    assert m["regret_rel"] == pytest.approx(0.02) and m["regret_res_rel"] == 0 and m["regret_res_s"] == 0
    m = R.rank_metrics([1.0, 1.02, 2.0], [0.3, 0.9, 0.1], resolution=0.027)
    assert m["tie_best"] == 0 and m["regret_rel"] == pytest.approx(1.0) and m["regret_res_s"] == pytest.approx(1.0)
    assert m["spearman"] == pytest.approx(-0.5)
    tied = R.rank_metrics([1.0, 3.0], [5.0, 5.0])  # equal scores share the pick
    assert tied["same_best"] == 0.5 and tied["regret_s"] == pytest.approx(1.0)


def test_rank_summary_says_how_much_regret_is_below_the_resolution():
    df = pd.DataFrame(dict(circuit=["a"] * 3 + ["b"] * 3, t=[1.0, 1.01, 2.0, 1.0, 1.5, 2.0],
                           p=[2.0, 1.0, 3.0, 2.0, 1.0, 3.0]))
    s = R.rank_summary(R.rank_table(df, ["p"])).iloc[0]
    assert s.circuits == 2 and s.tie_best == 0.5 and s.same_best == 0
    assert s.regret_s_sum == pytest.approx(0.51) and s.regret_res_s_sum == pytest.approx(0.5)
    assert s.regret_below_res == pytest.approx(0.01 / 0.51)


@pytest.mark.parametrize("by", ["circuit", "family"])
def test_held_out_never_trains_on_the_test_group(by):
    df = pd.DataFrame(dict(circuit=[f"c{i // 3}" for i in range(60)], family=[f"f{i // 12}" for i in range(60)],
                           x=np.arange(60.0)))
    seen = []

    def score(train, test):
        assert not set(train[by]) & set(test[by])
        seen.append(set(test[by]))
        return test.x.to_numpy()

    out = R.held_out(df, score, by=by)
    assert np.array_equal(out, df.x.to_numpy())  # every row scored once, in place
    assert len(seen) == 5 and set().union(*seen) == set(df[by])
    with pytest.raises(ValueError):
        R.held_out(df.assign(family="one"), score, by="family")


def toy(n_circuits=40, plans=6, seed=0):
    """Plans whose measured time is the predicted one x a circuit's level x exp(0.3 x): x changes the order."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_circuits):
        level = rng.normal(0.1, 0.05)
        for _ in range(plans):
            x, cm = rng.uniform(0, 1), rng.uniform(0.0100, 0.0105)
            rows.append(dict(circuit=f"c{c}", family=f"f{c % 4}", x=x, noise=rng.uniform(), cm=cm,
                             t=cm * math.exp(level + 0.3 * x + rng.normal(0, 0.003))))
    return pd.DataFrame(rows)


def test_residual_model_learns_the_order_and_ignores_the_level():
    d = toy()
    train, test = d[d.circuit < "c30"], d[d.circuit >= "c30"]
    kw = dict(nthread=2)
    order = R.ResidualModel(["x", "noise"], level=False, **kw).fit(train)
    rk = R.rank_summary(R.rank_table(test.assign(res=order.seconds(test)), ["cm", "res"])).set_index("predictor")
    assert rk.loc["res", "regret_rel_mean"] < 0.25 * rk.loc["cm", "regret_rel_mean"]
    assert rk.loc["res", "spearman_median"] > 0.9
    assert abs(float(np.mean(order.predict(test)))) < 0.02  # centred target: no level in the output
    # a level per circuit added to the times doesn't change the order model
    shifted = train.assign(t=train.t * np.exp(train.circuit.map({c: 0.2 * i for i, c in enumerate(train.circuit.unique())})))
    again = R.ResidualModel(["x", "noise"], level=False, **kw).fit(shifted)
    assert np.allclose(again.predict(test), order.predict(test), atol=1e-5)
    # the level model carries the mean of the training levels
    level = R.ResidualModel(["x", "noise"], level=True, **kw).fit(train)
    err = lambda p: float(np.median(np.abs(p / test.t - 1)))
    assert err(level.seconds(test)) < 0.5 * err(test.cm.to_numpy())


def test_centred_and_target():
    d = pd.DataFrame(dict(circuit=["a", "a", "b"], x=[1.0, 3.0, 5.0], t=[2.0, 1.0, 1.0], cm=[1.0, 1.0, 2.0]))
    assert R.centred(d, ["x"]).d_x.tolist() == [-1.0, 1.0, 0.0]
    assert np.allclose(R.target(d), np.log([2.0, 1.0, 0.5]))


def test_ranker_score_is_lower_for_faster_plans():
    d = toy(seed=1).assign(log_cm=lambda df: np.log(df.cm))
    train, test = d[d.circuit < "c30"], d[d.circuit >= "c30"]
    s = R.ranker_score(["x", "log_cm"], "pair", rounds=60, nthread=2)(train, test)
    rk = R.rank_summary(R.rank_table(test.assign(ranker=s), ["ranker"])).iloc[0]
    assert rk.spearman_median > 0.8


# ------------------------------------------------------------------------------------------------ selection

def test_config_names():
    assert S.config_name("fc", 10.0) == "fc" and S.config_name("gn", None) == "gn"
    assert S.config_name("mf", float("nan")) == "mf"
    assert S.config_name("fc", 1.0) == "fc@1" and S.config_name("jdrasil", 0.1) == "jdrasil@0.1"
    assert all(S.config_name(*S.CONFIGS[k]) == k for k in S.CONFIGS)
    assert set(S.SEVEN) <= set(S.CONFIGS) and set(S.SEVEN_1S) <= set(S.CONFIGS)


def test_network_inputs_of_small_circuits():
    circ = ghz(6)
    tn, arrays, lg, _ = network(circ)
    f = S.network_inputs(circ, tn, arrays, lg)
    assert set(S.NETWORK_FEATURES) <= set(f)
    assert f["tensors"] == len(tn.tensors) and f["qubits"] == 6 and f["lg_vertices"] == len(lg.bonds)
    assert f["ig_edges"] == 5 and f["ig_deg_max"] == 2 and f["ig_density"] == pytest.approx(5 / 15)  # a chain
    assert 0 < f["hyper_keep"] < 1 and 0 < f["diag_share"] <= 1  # CNOT halves are diagonal in the control
    g = S.network_inputs(qft(6), *network(qft(6))[:3])
    assert g["ig_density"] == 1.0 and g["ig_deg_max"] == 5  # every pair of qubits interacts


def plans_table():
    return pd.DataFrame(dict(
        planning_s=[0.1, 1.0, 10.0, 2.0], t=[1.0, 0.5, 0.4, np.nan], hash=["m", "a", "b", "c"],
        compile_s=[0.01, 0.02, 0.03, 0.04], steps_s=[0.001, 0.002, 0.003, 0.004], cm=[0.9, 0.6, 0.7, np.nan]),
        index=["mf", "fc@1", "jdrasil", "gn"])


def test_process_row_accounts_for_everything_that_was_run():
    p = plans_table()
    base = S.process_row(p, (), "oracle")
    assert base["picked"] == "mf" and base["overhead_s"] == 0 and base["nstar"] == 0 and base["saving_s"] == 0
    r = S.process_row(p, ("fc@1", "gn"), "oracle")
    # gn's plan can't be contracted: its planning is paid, the pick is among the runnable ones
    assert r["picked"] == "fc@1" and r["planning_s"] == pytest.approx(3.1) and r["n_run"] == 3
    assert r["overhead_s"] == pytest.approx(1.0 + 2.0 + 0.02 - 0.01)
    assert r["saving_s"] == pytest.approx(0.5) and r["nstar"] == pytest.approx(r["overhead_s"] / 0.5)
    s = S.process_row(p, ("fc@1", "jdrasil"), "score", "cm", candidate_cost=("compile_s", "steps_s"), extra_s=0.5)
    assert s["picked"] == "fc@1"  # the smallest predicted time, not the fastest plan
    assert s["select_s"] == pytest.approx(0.06 + 0.006 + 0.5)
    assert s["overhead_s"] == pytest.approx(11.0 + 0.066 + 0.5 - 0.01)
    assert S.process_row(p, ("nothing",), "oracle")["n_run"] == 1  # a configuration that was not run is ignored
    first = S.process_row(p, ("gn", "jdrasil"), "first")
    assert first["picked"] == "jdrasil"
    # a configuration that returned MinFill's plan costs its planning and nothing to choose
    same = pd.concat([p, pd.DataFrame(dict(planning_s=0.3, t=1.0, hash="m", compile_s=0.01, steps_s=0.001, cm=0.9),
                                      index=["tamaki@0.1"])])
    r = S.process_row(same, ("tamaki@0.1",), "score", "cm", candidate_cost=("compile_s", "steps_s"))
    assert r["overhead_s"] == pytest.approx(0.3) and r["saving_s"] == 0 and math.isinf(r["nstar"])


def test_break_even_and_total_ratio():
    assert S.break_even(10.0, 0.5) == 20 and math.isinf(S.break_even(1.0, -0.1)) and S.break_even(0.0, 0.0) == 0
    rows = pd.DataFrame(dict(fixed_mf_s=[0.1, 0.1], overhead_s=[1.0, 3.0], t_pick=[0.5, 1.0], t_mf=[1.0, 1.0]))
    assert S.total_time_ratio(rows, 10) == pytest.approx((1.1 + 5 + 3.1 + 10) / (0.2 + 20))


def test_choose_top_and_paying():
    gain = pd.DataFrame(dict(a=[0.3, 0.0], b=[0.1, 0.2], c=[0.2, 0.05]))
    assert S.choose_top(gain, 2) == [("a", "c"), ("b", "c")]
    plan = pd.DataFrame(dict(a=[10.0, 10.0], b=[1.0, 1.0], c=[0.1, 0.1]))
    # N t_mf x saving against the planning seconds: at N = 1 only c pays on the first circuit, nothing on the second
    assert S.choose_paying(gain, plan, [1.0, 1.0], n=1, k=2) == [("c",), ()]
    assert S.choose_paying(gain, plan, [1.0, 1.0], n=10, k=2) == [("c",), ("b", "c")]
    assert S.choose_paying(gain, plan, [1.0, 1.0], n=1000, k=1) == [("a",), ("b",)]
    assert S.choose_paying(gain, plan, [1.0, 1.0], n=1000, k=1, margin=100.0) == [("c",), ("b",)]


def test_selector_learns_which_generator_pays():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(dict(size=rng.uniform(0, 1, 200), other=rng.uniform(0, 1, 200)))
    gain = pd.DataFrame(dict(g1=np.where(x["size"] > 0.5, 0.4, 0.0), g2=np.where(x["size"] > 0.5, 0.0, 0.3)))
    gain.loc[:5, "g2"] = np.nan  # no runnable plan
    planning = pd.DataFrame(dict(g1=np.full(200, 10.0), g2=1.0 + x.other))
    m = S.GeneratorSelector(["size", "other"], ["g1", "g2"], nthread=2, no_plan=0.0).fit(x[:150], gain[:150], planning[:150])
    g, p = m.predict(x[150:])
    top = [s[0] for s in S.choose_top(g, 1)]
    assert np.mean(np.array(top) == np.where(x["size"][150:] > 0.5, "g1", "g2")) > 0.9
    assert np.allclose(p.g1, 10.0, rtol=0.02) and np.corrcoef(p.g2, planning.g2[150:])[0, 1] > 0.9


# ------------------------------------------------------------------------------------------------ committed tables

def test_every_timed_benchmark_plan_has_a_prediction():
    import rr_data

    t = pd.read_csv(RES / "bench_table.csv")
    for mode in ("hyper", "dense"):
        timed = t[(t["mode"] == mode) & t.timing_status.isin(rr_data.OK) & t["mean"].notna()]
        d = rr_data.plans(mode)
        assert len(d) == timed.drop_duplicates(["circuit", "hash"]).shape[0]
        assert d.cm.notna().all() and (d.cm > 0).all() and d[R.PAPER_FEATURES].notna().all().all()
        assert np.allclose(d.log2_flops, d.log2_flops_compiled)
    c = rr_data.configs("hyper")
    assert c.groupby("circuit").size().eq(13).all() and c.circuit.nunique() == 254


def test_held_out_predictions_are_complete():
    p = pd.read_csv(RES / "rr_predictions.csv")
    learned = [c for c in p.columns if "@" in c]
    assert {"res_order@cv", "res_order@lofo", "paper_ndcg@cv", "paper_ndcg@lofo", "res_level@cv"} <= set(learned)
    assert p[learned].notna().all().all()
    b = p[p.set == "bench_hyper"]
    assert b.family.nunique() == 14 and len(b) == len(b.drop_duplicates(["circuit", "hash"]))


def test_selection_summary_is_consistent_with_the_benchmark():
    s = pd.read_csv(RES / "rr_select_summary.csv").set_index("strategy")
    best = pd.read_csv(RES / "bench_limits_best.csv").set_index("anytime_limit")
    assert s.loc["minfill", "circuits"] == best.loc[10.0, "circuits"]
    assert s.loc["minfill", ["ratio_n1", "ratio_n1000"]].tolist() == [1.0, 1.0] and s.loc["minfill", "overhead_sum_s"] == 0
    # the best of the seven standard plans: the same saving as the benchmark's own table
    assert s.loc["all7 | oracle", "saving_total"] == pytest.approx(best.loc[10.0, "saving_pct"] / 100, abs=1e-4)
    assert s.loc["all7@1s | oracle", "saving_total"] == pytest.approx(best.loc[1.0, "saving_pct"] / 100, abs=1e-4)
    # nothing saves more per contraction than the oracle over every configuration, and none is free
    assert (s.saving_total <= s.loc["oracle_one | oracle", "saving_total"] + 1e-9).all()
    assert (s.drop(index="minfill").overhead_sum_s >= 0).all()
    picks = pd.read_csv(RES / "rr_select_picks.csv.gz")
    assert (picks.regret_s > -1e-12).all() and picks.groupby("strategy").circuit.nunique().eq(229).all()


def test_pipeline_table():
    t = pd.read_csv(RES / "cm_pipeline.csv").set_index(["mode", "step_statistic"])
    assert set(t.index.get_level_values(0)) == {"hyper", "dense"}
    for mode in ("hyper", "dense"):
        r = t.loc[(mode, "median")]
        assert r.plans > 100 and 0.99 < r.pipeline_over_measured_median < 1.04
        assert r.pipeline_over_measured_median < r.plain_sum_over_measured_median < 1.15
