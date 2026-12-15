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


def test_repeats_rule():
    assert B.repeats_for(0.1, 120) == 50  # short plans keep the standard 50
    assert B.repeats_for(2.4, 120) == 50
    assert B.repeats_for(4.0, 120) == 30
    assert B.repeats_for(20.0, 120) == 6
    assert B.repeats_for(60.0, 120) == 5  # never fewer than 5
    assert B.repeats_for(0.0, 120) == 50 and B.repeats_for(float("nan"), 120) == 50
