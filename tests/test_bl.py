"""Larger circuits (`experiments/bl_*`): the generator fix for unreadable solver output, and the helpers that
size a plan without running it."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from qctn.circuits import Circuit, Gate, controlled
from qctn.execute import compile_plan, leaf_arrays
from qctn.plans import pace
from qctn.plans import qxtools as qx
from qctn.plans.generators import generate
from qctn.tn import build

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import bl_core as B  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def toy(n=4):
    x = np.array([[0, 1], [1, 0]], complex)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    gates = [Gate("h", (0,), h)] + [Gate("cx", (i, i + 1), controlled(x)) for i in range(n - 1)]
    circ = Circuit("toy", n, gates, [])
    return circ, build(circ)


# What Jdrasil printed on QNN_18 when stopped after 0.1 s: a JVM stack trace. `parse_td` reads a two-word line
# as a tree edge, and "at jdrasil..." isn't one.
JVM_TEXT = ("Exception in thread \"main\" java.lang.NullPointerException\n"
            "\tat jdrasil.Heuristic.main(Heuristic.java:120)\n")


@pytest.mark.parametrize("text", [JVM_TEXT, "s td x y z\n", "s td 3\n", "b one 1 2\n"])
def test_unparseable_solver_output_falls_back_to_minfill(monkeypatch, text):
    _, tn = toy()
    with pytest.raises((ValueError, IndexError)):
        qx.parse_td(text)
    monkeypatch.setattr(pace, "run", lambda solver, gr, **kw: pace.SolverRun(solver, text, 0.1, 143, True))
    g = generate(tn, "jdrasil", time_limit=0.1)
    mf = generate(tn, "mf")
    assert g.fallback and g.steps == mf.steps and g.width == mf.width
    assert g.meta["unparseable"].split(":")[0] in ("ValueError", "IndexError")
    assert g.meta["stopped"] and g.meta["returncode"] == 143


def test_readable_output_is_not_marked(monkeypatch):
    _, tn = toy()
    monkeypatch.setattr(pace, "run", lambda solver, gr, **kw: pace.SolverRun(solver, "c nothing\n", 0.1, 143, True))
    g = generate(tn, "tamaki", time_limit=0.1)  # no decomposition at all: the old fallback, no new mark
    assert g.fallback and "unparseable" not in g.meta


def test_step_memory_counts_the_executor_peak_and_copies():
    circ, tn = toy(6)
    arrays = leaf_arrays(circ, tn)
    steps = generate(tn, "mf").steps
    p = compile_plan(tn, steps, hyper=True, arrays=arrays)
    from qctn.cost.steps import program_steps

    peak, with_copies, at = B.step_memory(p, program_steps(p, "cupy"))
    assert peak == p.peak_elements and with_copies >= peak and -1 <= at < len(p.ops)


def test_plan_size_and_fit_class():
    if not all(f.exists() for f in B.CALIBRATIONS.values()):
        pytest.skip("no V100 calibration in results/")
    circ, tn = toy(6)
    arrays = leaf_arrays(circ, tn)
    s = B.plan_size(tn, generate(tn, "mf").steps, arrays, B.models())
    assert s["ops"] == len(tn.tensors) - 1 and s["peak_copy_gb"] >= s["peak_gb"] > 0
    assert 0 < s["pred_a_s"] < 0.01 and s["steps_beyond_grid"] == 0 and s["beyond_grid_share"] == 0
    assert math.isclose(s["host_s"] + s["device_s"], s["pred_a_s"], rel_tol=0.5)
    assert B.fit_class(s, 1.0) == "fits" and B.fit_class(dict(s, peak_copy_gb=16.5), B.CARD_GB) == "memory"
    assert B.fit_class(dict(error="more than 52 labels"), B.CARD_GB) == "labels"


def test_sweep_selection_helpers():
    import pandas as pd

    import bl_sizes as S

    df = pd.DataFrame(dict(
        circuit=["RQC_2_8_20", "RQC_2_8_21", "RQC_2_8_22", "RQC_2_8_30", "QFT_qasm_30", "QFT_qasm_31"],
        series=["RQC 2x8"] * 4 + ["qasm:qft"] * 2, gates=[100, 100, 110, 150, 500, 500],
        tensors=[200, 200, 220, 300, 900, 900], peak_copy_gb=[1.0, 1.0, 14.0, None, 2.0, 2.0],
        pred_a_s=[0.5, 0.5, 2.0, None, 1.0, 4.0], error=[None, None, None, "more than 52 labels", None, None]))
    d = S.distinct_networks(df)
    # depth 21 adds no gate on this grid: the same network as depth 20. QASM files are never merged.
    assert d.circuit.tolist() == ["RQC_2_8_20", "RQC_2_8_22", "RQC_2_8_30", "QFT_qasm_30", "QFT_qasm_31"]
    assert S.classify(d, B.FIT_GB).tolist() == ["fits", "memory", "labels", "fits", "fits"]
    t = pd.DataFrame(dict(pred_a_s=[1.0, 1.1, 2.0, 4.0, 4.1, 8.0]))
    assert S.thin(t, 3).pred_a_s.tolist() == [1.0, 2.0, 8.0] and len(S.thin(t, 10)) == 6
    assert S.spaced(pd.DataFrame(dict(x=range(10))), 2).x.tolist() == [4, 9]


def test_time_by_rule_and_skip_reason():
    from types import SimpleNamespace

    import bl_time as T

    circ, tn = toy(6)
    arrays = leaf_arrays(circ, tn)
    prog = compile_plan(tn, generate(tn, "mf").steps, hyper=True, arrays=arrays)
    a = SimpleNamespace(backend="numpy", cap=1e9, min_repeats=5, max_repeats=12, max_run=60.0, max_gb=B.CARD_GB)
    tm = T.time_by_rule(prog, arrays, a)  # the cap is never reached: the most repeats
    assert tm.status == "ok" and len(tm.times) == 12 and len(tm.warmup) == 1 and tm.result is not None
    a.cap = 1e-12  # one run is over the cap: the fewest repeats, completed in a second pass
    tm = T.time_by_rule(prog, arrays, a)
    assert tm.status == "ok" and len(tm.times) == 5 and len(tm.wall) == 5
    ok = dict(peak_copy_gb=12.0, pred_a_s=2.0)
    assert T.skip_reason(ok, a) == ""
    assert T.skip_reason(dict(ok, peak_copy_gb=15.9), a).startswith("memory")
    assert T.skip_reason(dict(ok, pred_a_s=60.0), a).startswith("predicted_slow")
    assert T.skip_reason(dict(error="more than 52 labels"), a).startswith("compile")
    assert T.plan_seconds(1.0, a) == pytest.approx((1 + 5) * 1.12 + T.OVERHEAD_S)  # the cap of 1e-12 s still holds


def test_cotengra_extension_inputs_and_paths():
    import bl_ext_cotengra as X

    circ, tn = toy(5)
    arrays = leaf_arrays(circ, tn)
    inputs, size = X.hyper_inputs(tn, arrays)
    prog = compile_plan(tn, generate(tn, "mf").steps, hyper=True, arrays=arrays)
    assert [tuple(size[x] for x in row) for row in inputs] == [tuple(s) for s in prog.leaf_shapes]
    assert X.path_to_ssa([(0, 1), (0, 1), (0, 1)], 4) == [[0, 1], [2, 3], [4, 5]]
    assert X.path_to_ssa([(1, 2), (0, 1)], 3) == [[1, 2], [0, 3]]
    assert "cotengra" in X.LABEL and X.DATASET.name.endswith("ext_cotengra")


def _runs():
    """One circuit's generator runs as `bl_results.load` gives them: MinFill 4 s; FlowCutter 1 s at both limits;
    Jdrasil 0.5 s at 10 s and out of memory at 1 s; Girvan-Newman 0.4 s after 100 s of planning; Tamaki's plan
    has the fewest flops, is predicted fastest and fails the memory rule."""
    import pandas as pd

    rows = [("mf", None, 0.2, "ok", "ok", 4.0, 40.0, 3.5, 6.0), ("gn", None, 100.0, "ok", "ok", 0.4, 33.0, 0.5, 5.0),
            ("minfill_mrs", 10.0, 1.0, "ok", "none", None, 50.0, 90.0, 100.0),
            ("minfillbg_mrs", 10.0, 5.0, "ok", "ok", 4.0, 40.0, 3.5, 6.0),
            ("fc", 10.0, 10.0, "ok", "ok", 1.0, 36.0, 0.8, 9.0), ("fc", 1.0, 1.0, "ok", "ok", 1.0, 36.0, 0.8, 9.0),
            ("tamaki", 10.0, 10.0, "ok", "oom", None, 30.0, 0.1, 14.0), ("tamaki", 1.0, 1.2, "ok", "oom", None, 30.0, 0.1, 14.0),
            ("jdrasil", 10.0, 10.0, "ok", "ok", 0.5, 35.0, 0.6, 12.0), ("jdrasil", 1.0, 1.1, "ok", "oom", None, 37.0, 0.7, 13.5)]
    df = pd.DataFrame(rows, columns=["generator", "time_limit", "planning_s", "status", "timing", "mean",
                                     "log2_flops_plan", "pred_a_s_plan", "peak_copy_gb_plan"])
    return df.assign(circuit="X", plan=[f"h{i}" for i in (0, 1, 2, 0, 4, 4, 6, 6, 8, 9)], compile_s=0.1,
                     group="candidates, large steps", family="RQC", tensors=1000)


def test_strategies_and_break_even():
    import bl_results as S

    s = S.strategies(_runs(), gn_limit=30.0, limit_gb=B.FIT_GB)
    assert s["minfill"]["time"] == 4.0 and s["minfill"]["planning"] == pytest.approx(0.2)
    # Girvan-Newman took 100 s: over the limit it gives no plan and costs the limit
    assert s["best7"]["pick"] == "jdrasil" and s["best7"]["time"] == 0.5
    assert s["best7"]["planning"] == pytest.approx(0.2 + 30 + 1 + 5 + 10 + 10 + 10)
    assert s["best7_1s"]["pick"] == "fc" and s["best7_1s"]["planning"] == pytest.approx(0.2 + 30 + 1 + 5 + 1 + 1.2 + 1.1)
    # the selectors apply the memory rule (13 GB): Tamaki's plan is out, Jdrasil's passes at 10 s
    assert s["flops7"]["pick"] == "jdrasil" and s["model7"]["pick"] == "jdrasil" and not s["model7"]["failed"]
    # at 1 s the model's pick is FlowCutter's plan (Jdrasil's 13.5 GB fails the rule)
    assert s["model7_1s"]["pick"] == "fc" and s["model7_1s"]["time"] == 1.0
    assert s["mf_fc1"]["time"] == 1.0 and s["mf_fc1"]["planning"] == pytest.approx(1.2)
    with_gn = S.strategies(_runs(), gn_limit=300.0, limit_gb=B.FIT_GB)
    assert with_gn["best7"]["pick"] == "gn" and with_gn["best7"]["planning"] == pytest.approx(136.2)
    # a selector whose pick doesn't run falls back to the MinFill plan
    loose = S.strategies(_runs(), gn_limit=30.0, limit_gb=B.CARD_GB)
    assert loose["model7"]["pick"] == "tamaki" and loose["model7"]["failed"] and loose["model7"]["time"] == 4.0
    ct = S.circuits_table(_runs(), 30.0, B.FIT_GB).set_index("strategy")
    assert ct.loc["best7", "saving_s"] == pytest.approx(3.5)
    assert ct.loc["best7", "breakeven"] == pytest.approx((66.2 - 0.2) / 3.5)  # an oracle: no selection cost
    assert ct.loc["model7", "breakeven"] == pytest.approx((66.2 + 0.5 - 0.2) / 3.5)  # compiling 5 distinct plans
    assert ct.loc["mf_fc1", "breakeven"] == pytest.approx(1.0 / 3.0)
    st = S.summarise(ct.reset_index()).set_index(["group", "strategy"])
    assert st.loc[("candidates, all", "mf_fc1"), "pays_within_1"] == 1


def test_networks_with_another_seed_and_the_additions_rule():
    import pandas as pd

    import bl_additions as A
    from qctn.bench import network_hash

    c42, _, tn42, arr42 = B.network("RQC_3_4_12")
    c1, _, tn1, arr1 = B.network("RQC_3_4_12[seed=1]")
    assert c42.seed == 42 and "[seed=" not in c42.label()
    assert c1.seed == 1 and c1.label() == c42.label() + "[seed=1]"
    assert list(tn1.tensors.values()) == list(tn42.tensors.values())  # the structure doesn't depend on the draw
    assert network_hash(tn1, arr1) != network_hash(tn42, arr42)  # the hyperindex groups do
    assert B.network_of(dict(circuit="RQC_3_4_12[seed=1]", source=c1.label()))[0].seed == 1
    with pytest.raises(RuntimeError):
        B.network_of(dict(circuit="RQC_3_4_12[seed=1]", source=c42.label()))
    d = pd.DataFrame(dict(x=range(10)))
    assert A.even(d, 4).x.tolist() == [0, 3, 6, 9] and len(A.even(d, 20)) == 10
    res = pd.DataFrame(dict(circuit=[f"RQC_2_9_{k}" for k in range(12)], strategy="best7", gn_limit_s=30.0,
                            group="candidates, large steps", family="RQC", pick="fc", t_mf=range(1, 13),
                            saving_share=[0.0] * 5 + [0.5] * 2 + [0.9] * 5))
    s = A.pick_seeds(res)
    assert s.outcome.value_counts().to_dict() == {"none": 4, "large": 4, "middle": 2}
    assert s[s.outcome == "none"].t_mf.tolist() == [1, 2, 4, 5]


@pytest.mark.parametrize("name", ["RQC_3_3_12", "QFT_6", "GHZ_5"])
def test_gate_order_plan_is_valid_and_gives_minfills_value(name):
    import bl_gate_order as G
    from qctn.bench import from_ssa, plan_hash, to_ssa
    from qctn.execute import contract_plan

    _, circ, tn, arrays = B.network(name)
    steps = G.gate_order_steps(tn)
    leaves = list(tn.tensors)
    # a valid plan: every tensor used once, one result, and it survives the benchmark's step format
    assert len(steps) == len(leaves) - 1
    assert sorted(x for a, b, _ in steps for x in (a, b) if x in tn.tensors) == sorted(leaves)
    ssa = to_ssa(leaves, steps)
    assert len(plan_hash("0" * 16, ssa)) == 16 and len(from_ssa(leaves, ssa)) == len(steps)
    # inputs first, then the gate tensors in circuit order, then the outputs
    n = circ.n_qubits
    used = [steps[0][0]] + [b for _, b, _ in steps]
    gates = [t for t in leaves if t not in set(tn.inputs) | set(tn.outputs)]
    assert used == tn.inputs + gates + tn.outputs and len(tn.inputs) == n
    mf = generate(tn, "mf").steps
    for hyper in (True, False):
        p = compile_plan(tn, steps, hyper=hyper, arrays=arrays)
        # the running tensor is the state vector, with the gate's bond as one more axis inside a two-qubit gate
        # (dimension 2; 4 for a SWAP)
        assert p.max_elements <= 2 ** n * max(tn.dims.values())
        ours = contract_plan(tn, steps, arrays, hyper=hyper)
        theirs = contract_plan(tn, mf, arrays, hyper=hyper)
        assert np.allclose(ours, theirs, rtol=1e-9, atol=1e-12) and ours.size == 1
    assert "gate-order" in G.LABEL and G.GENERATOR == "gate_order" and G.DATASET.name.endswith("ext_gate_order")
    with pytest.raises(ValueError):
        G.gate_order_steps(build(circ, inputs=False, outputs=False))


def test_repeats_rule():
    assert B.repeats_for(0.1, 120) == 50  # short plans keep the standard 50
    assert B.repeats_for(2.4, 120) == 50
    assert B.repeats_for(4.0, 120) == 30
    assert B.repeats_for(20.0, 120) == 6
    assert B.repeats_for(60.0, 120) == 5  # never fewer than 5
    assert B.repeats_for(0.0, 120) == 50 and B.repeats_for(float("nan"), 120) == 50
