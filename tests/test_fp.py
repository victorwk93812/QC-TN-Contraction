"""Full-process benchmark (experiments/fp_core.py): strategies, break-even repeats, held-out scoring. CPU only."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import fp_core as F  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def one_circuit(**over) -> pd.DataFrame:
    """MinFill 1.0 s per contraction after 0.1 s of planning; fc 0.8 s after 10 s; gn 1.2 s after 2 s."""
    d = pd.DataFrame(dict(
        circuit="c", generator=["mf", "fc", "gn"], t=[1.0, 0.8, 1.2], se=[0.01, 0.01, 0.01],
        plan_s=[0.1, 10.0, 2.0], compile_s=[0.0, 0.0, 0.0], log2_flops=[20.0, 30.0, 10.0],
        pred_run_s=[1.0, 0.8, 1.2], split="train", family="X", size_bin="<=500", tensors=100.0))
    return d.assign(**over)


def rows(plans: pd.DataFrame, specs=None) -> pd.DataFrame:
    costs = plans[["circuit", "generator", "plan_s"]]
    return F.evaluate(plans, costs, specs or F.strategy_specs()).set_index("strategy")


def test_break_even():
    assert F.break_even(12.0, 0.2) == pytest.approx(60.0)
    assert F.break_even(12.0, 0.0) == math.inf and F.break_even(12.0, -0.1) == math.inf
    assert F.break_even(0.0, 0.0) == 0.0  # MinFill itself: nothing to pay back
    assert F.break_even(-0.05, 0.2) == 0.0  # a quicker generator and a faster plan: ahead from the start
    assert F.break_even(-0.05, -0.2) == math.inf  # ahead for a fraction of a repeat only, then behind for good


def test_nstar_on_a_hand_made_circuit():
    r = rows(one_circuit())
    # the oracle runs all three generators (12.1 s, against MinFill's 0.1 s) and saves 0.2 s per contraction
    assert r.loc["oracle", "picked"] == "fc"
    assert r.loc["oracle", "saving_s"] == pytest.approx(0.2)
    assert r.loc["oracle", "overhead_seq_s"] == pytest.approx(12.0)
    assert r.loc["oracle", "nstar_seq"] == pytest.approx(60.0)
    assert r.loc["oracle", "nstar_par"] == pytest.approx(9.9 / 0.2)  # side by side: the slowest generator, 10 s
    # at N* the totals are equal: fixed + N * t
    n = r.loc["oracle", "nstar_seq"]
    assert 12.1 + n * 0.8 == pytest.approx(0.1 + n * 1.0)
    assert r.loc["always_fc", "nstar_seq"] == pytest.approx(9.9 / 0.2)  # runs fc only
    assert r.loc["always_gn", "nstar_seq"] == math.inf                 # slower than MinFill: never
    assert r.loc["minfill", "nstar_seq"] == 0.0 and r.loc["minfill", "saving_s"] == 0.0
    assert r.loc["random", "t_pick"] == pytest.approx(1.0) and r.loc["random", "nstar_seq"] == math.inf
    assert r.loc["flops", "picked"] == "gn" and r.loc["flops", "regret_s"] == pytest.approx(0.4)
    assert r.loc["pair_gn_oracle", "picked"] == "mf" and r.loc["pair_gn_oracle", "overhead_seq_s"] == pytest.approx(2.0)
    assert "always_tamaki" not in r.index  # no such plan for this circuit


def test_selection_costs_and_ties():
    d = one_circuit(compile_s=[0.01, 0.02, 0.03], log2_flops=[20.0, 20.0, 30.0], features_s=[0.001, 0.002, 0.004],
                    score=[1.0, 2.0, 0.0])
    specs = F.strategy_specs({"ranker": "score"})
    costs = d[["circuit", "generator", "plan_s"]]
    r = F.evaluate(d, costs, specs, predict_s=0.5).set_index("strategy")
    fixed_mf = 0.1 + 0.01
    # fewest flops: mf and fc tie, each with weight 1/2; every candidate is compiled
    assert r.loc["flops", "picked"] == "mf+fc" and r.loc["flops", "t_pick"] == pytest.approx(0.9)
    assert r.loc["flops", "overhead_seq_s"] == pytest.approx(12.1 + 0.06 - fixed_mf)
    # ranker: features of all three, one model call, and the chosen plan's compile
    assert r.loc["ranker", "picked"] == "fc"
    assert r.loc["ranker", "overhead_seq_s"] == pytest.approx(12.1 + 0.007 + 0.5 + 0.02 - fixed_mf)
    assert r.loc["minfill", "overhead_seq_s"] == pytest.approx(0.0)


def test_a_generator_without_a_timed_plan_is_still_paid_for():
    d = one_circuit()
    costs = pd.concat([d[["circuit", "generator", "plan_s"]],
                       pd.DataFrame(dict(circuit=["c"], generator=["tamaki"], plan_s=[10.2]))])
    r = F.evaluate(d, costs, F.strategy_specs()).set_index("strategy")
    assert r.loc["oracle", "plan_seq_s"] == pytest.approx(22.3) and r.loc["oracle", "plan_par_s"] == pytest.approx(10.2)
    assert r.loc["oracle", "candidates"] == 3


def test_shorter_time_limit():
    d = pd.concat([one_circuit(), pd.DataFrame(dict(
        circuit="c", generator=["minfillbg_mrs", "tamaki"], t=[0.7, 0.9], se=0.01, plan_s=[3.0, 10.2],
        compile_s=0.0, log2_flops=[5.0, 6.0], pred_run_s=[0.7, 0.9], split="train", family="X", size_bin="<=500",
        tensors=100.0))], ignore_index=True)
    costs = d[["circuit", "generator", "plan_s"]]
    same, _ = F.apply_limit(d, costs, 10.0)
    assert (same.t == d.t).all() and not same.stopped.any()
    p, c = F.apply_limit(d, costs, 1.0)
    got = dict(zip(c.generator, c.plan_s))
    assert got == pytest.approx({"mf": 0.1, "fc": 1.0, "gn": 2.0, "minfillbg_mrs": 1.0, "tamaki": 1.2})
    p = p.set_index("generator")
    assert p.loc["minfillbg_mrs", "t"] == 1.0 and p.loc["minfillbg_mrs", "log2_flops"] == 20.0  # MinFill's plan
    assert p.loc["minfillbg_mrs", "stopped"] and p.loc["tamaki", "t"] == 0.9 and p.loc["fc", "t"] == 0.8
    r = F.evaluate(p.reset_index(), c, F.strategy_specs()).set_index("strategy")
    assert r.loc["oracle", "picked"] == "fc" and r.loc["oracle", "overhead_seq_s"] == pytest.approx(5.3 - 0.1)


def test_minfill_strategy_is_the_full_runs_minfill_timing():
    timing = pd.read_csv(RESULTS / "p4full_timing.csv")
    gens = pd.read_csv(RESULTS / "p3_generators_all.csv")
    for mode, circuits in (("hyper", 224), ("dense", 203)):
        plans, costs = F.candidates(timing, gens, mode)
        assert plans.circuit.nunique() == circuits
        assert (plans.groupby("circuit").source.nunique() == 1).all()  # one network per circuit
        r = F.evaluate(plans, costs, F.strategy_specs())
        mf = r[r.strategy == "minfill"].set_index("circuit")
        ref = timing[(timing["mode"] == mode) & (timing.generator == "mf") & (timing.status == "ok")]
        ref = ref.set_index("circuit")["mean"]
        assert len(mf) == circuits
        np.testing.assert_array_equal(mf.t_pick.to_numpy(), ref.loc[mf.index].to_numpy())
        np.testing.assert_array_equal(mf.t_mf.to_numpy(), mf.t_pick.to_numpy())
        assert (mf.saving_s == 0).all() and (mf.overhead_seq_s == 0).all() and (mf.nstar_seq == 0).all()
        oracle = r[r.strategy == "oracle"].set_index("circuit")
        best = plans.groupby("circuit").t.min()
        np.testing.assert_array_equal(oracle.t_pick.to_numpy(), best.loc[oracle.index].to_numpy())
        assert (r.regret_s >= 0).all() and (oracle.regret_s == 0).all()


def test_committed_tables_agree_with_the_full_run():
    plans = pd.read_csv(RESULTS / "fp_plans.csv")
    picks = pd.read_csv(RESULTS / "fp_picks.csv")
    timing = pd.read_csv(RESULTS / "p4full_timing.csv").set_index(["plan", "mode"])["mean"]
    ref = timing.loc[list(zip(plans.plan, plans["mode"]))].to_numpy()
    np.testing.assert_allclose(plans.t.to_numpy(), ref, rtol=1e-5)  # the CSV keeps 6 significant digits
    mf = plans[plans.generator == "mf"].set_index(["mode", "circuit"]).t
    got = picks[picks.strategy == "minfill"].set_index(["mode", "circuit"]).t_pick
    np.testing.assert_allclose(got.to_numpy(), mf.loc[got.index].to_numpy(), rtol=1e-5)
    # every candidate has an out-of-fold score, and a circuit's plans share one fold
    assert plans[["pred_cv_s", "rk_ours_ndcg", "rk_ours_pair"]].notna().all().all()
    assert (plans.groupby(["mode", "circuit"]).fold.nunique() == 1).all()


def toy_rows(circuits: int = 23, seed: int = 0) -> pd.DataFrame:
    from qctn.rank.data import FEATURES

    rng = np.random.default_rng(seed)
    cols = sorted(set(FEATURES["ndcg"]) | set(FEATURES["pair"]))
    d = pd.DataFrame(rng.normal(size=(circuits * 4, len(cols))), columns=cols)
    d["circuit"] = np.repeat([f"c{i}" for i in range(circuits)], 4)
    d["base_id"], d["label"] = d.circuit, rng.uniform(0.8, 1.2, len(d))
    return d


def test_out_of_fold_never_scores_a_group_it_trained_on():
    d = toy_rows()
    seen = []

    def score(train, test):
        assert not set(train.circuit) & set(test.circuit)
        assert set(train.circuit) | set(test.circuit) == set(d.circuit)
        seen.extend(test.index)
        return np.full(len(test), float(len(seen)))

    out = F.out_of_fold(d, score, k=5, seed=42)
    assert sorted(seen) == list(d.index) and np.isfinite(out).all()  # every row scored exactly once
    folds = F.grouped_folds(d.circuit, 5, 42)
    assert sorted(pd.Series(folds).value_counts()) == [4, 4, 5, 5, 5]
    assert folds == F.grouped_folds(d.circuit.to_numpy()[::-1], 5, 42)  # depends on the set of circuits only
    assert folds != F.grouped_folds(d.circuit, 5, 1)


@pytest.mark.parametrize("objective", ["ndcg", "pair"])
def test_ranker_cross_validation_never_scores_a_circuit_it_trained_on(objective, monkeypatch):
    """Spy on the trainer: every circuit scored in a fold is absent from every model fitted in that fold,
    including the inner cross-validation that picks the round count and the rows that set the z-score."""
    from qctn.rank import train as T

    d = toy_rows()
    trained: list[set] = []
    real_fit, real_predict = T.fit, T.predict
    current: set = set()

    def spy_cv_rounds(train, *a, **k):
        current.update(train.base_id)
        return 3, None

    def spy_fit(train, *a, **k):
        current.update(train.base_id)
        return real_fit(train, *a, **k)

    def spy_predict(model, df, *a, **k):
        assert not current & set(df.base_id), "scored a circuit that was in the training rows"
        trained.append(set(current))
        current.clear()
        return real_predict(model, df, *a, **k)

    monkeypatch.setattr(T, "cv_rounds", spy_cv_rounds)
    monkeypatch.setattr(T, "fit", spy_fit)
    monkeypatch.setattr(T, "predict", spy_predict)
    out = F.out_of_fold(d, F.ranker_fold(objective, max_rounds=3, nthread=1), k=5, seed=42)
    assert np.isfinite(out).all() and len(trained) == 5
    folds = F.grouped_folds(d.circuit, 5, 42)
    for f, circuits in enumerate(trained):
        assert circuits == {c for c, g in folds.items() if g != f}


def test_ranker_fold_runs_with_the_real_trainer():
    d = toy_rows(circuits=10)
    out = F.out_of_fold(d, F.ranker_fold("ndcg", max_rounds=4, nthread=1), k=5, seed=42)
    assert np.isfinite(out).all()


def test_time_model_recovers_its_coefficients():
    rng = np.random.default_rng(0)
    ops, flops = rng.integers(100, 5000, 200).astype(float), 2.0 ** rng.uniform(10, 40, 200)
    t = 1e-4 * ops + 1e-12 * flops
    a, b, c = F.fit_time_model(ops, flops, t)
    assert a == pytest.approx(0, abs=1e-6) and b == pytest.approx(1e-4, rel=1e-6) and c == pytest.approx(1e-12, rel=1e-6)


def test_bootstrap_interval():
    lo, hi = F.bootstrap_ci(np.array([1.0] * 50 + [0.0] * 50))
    assert 0.38 < lo < 0.45 and 0.55 < hi < 0.62
    assert F.bootstrap_ci(np.array([2.0, 2.0, 2.0])) == (2.0, 2.0)
