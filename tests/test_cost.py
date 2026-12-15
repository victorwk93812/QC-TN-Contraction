"""The calibrated cost model (CPU; the GPU tests skip without CuPy and a device)."""
import json

import numpy as np
import pytest

from qctn import cost
from qctn.builders import ghz, qft
from qctn.cost import calibration as C
from qctn.cost.model import CostModel, pipeline
from qctn.cost.steps import (Step, by_letter, call, instantiate, make_step, memory_order, nditer_order,
                             output_memory, program_steps)
from qctn.cost.terms import path, terms, traversal, wide
from qctn.execute import compile_plan, leaf_arrays
from qctn.execute.executor import prepare
from qctn.plans import qxtools as qx
from qctn.tn import build


def _gpu():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


needs_gpu = pytest.mark.skipif(not _gpu(), reason="no CuPy GPU")


def program(circuit, hyper):
    tn = build(circuit)
    arr = leaf_arrays(circuit, tn)
    lg = qx.line_graph(tn)
    steps = qx.order_to_contraction_plan(qx.min_fill(lg)[1], lg)
    return compile_plan(tn, steps, hyper=hyper, arrays=arr), arr


def small_grid(kind, **kw):
    return C.grid(kind, n_structure=40, n_size=24, max_log2_el=10, max_log2_flops=14, **kw)


# ---------------------------------------------------------------- steps

@pytest.mark.parametrize("hyper", [False, True])
def test_program_steps_describe_the_program(hyper):
    prog, _ = program(qft(5), hyper)
    steps = program_steps(prog, "numpy")
    assert len(steps) == len(prog.ops)
    assert [s.c_shape for s in steps] == [tuple(op.out_shape) for op in prog.ops]
    assert sum(s.flops for s in steps) == prog.flops
    assert {s.kind for s in steps} == {"einsum" if hyper else "tensordot"}
    for s, op in zip(steps, prog.ops):
        if hyper:
            assert s.equation == op.eq  # the same letters as the executor's
        else:
            assert s.axes == op.axes


def run_checked(prog, arrays, xp, library):
    """Run `prog` step by step with the calls rebuilt from the steps; every operand must lie in memory as
    `program_steps` says, and the result must be the executor's."""
    steps = program_steps(prog, library)
    leaves = prepare(prog, arrays, xp, np.complex64)
    slots = list(leaves) + [None] * len(prog.ops)
    for op, s in zip(prog.ops, steps):
        a, b = slots[op.a], slots[op.b]
        assert memory_order(a, s.a) == (s.a_mem or s.a)
        assert memory_order(b, s.b) == (s.b_mem or s.b)
        slots[op.c] = call(s, xp)(a, b)
        assert slots[op.c].shape == s.c_shape
    return slots[prog.result_slot], steps


@pytest.mark.parametrize("circuit", [ghz(6), qft(6)])
def test_numpy_einsum_layout_is_predicted(circuit):
    """numpy.einsum allocates its result in the iterator's order, not always C order: the next step sees a
    transposed view, and `nditer_order` has to say which."""
    prog, arr = program(circuit, True)
    out, steps = run_checked(prog, arr, np, "numpy")
    assert out.shape == ()
    if circuit.name.lower().startswith("qft"):
        assert any(s.a_mem or s.b_mem for s in steps)  # the case exists in this plan


@needs_gpu
@pytest.mark.parametrize("hyper", [False, True])
def test_cupy_layout_is_predicted(hyper):
    import cupy

    prog, arr = program(qft(6), hyper)
    run_checked(prog, arr, cupy, "cupy")


@needs_gpu
def test_cupy_einsum_layout_on_the_grid():
    import cupy

    for s in small_grid("einsum"):
        a, b = instantiate(s, cupy)
        out = call(s, cupy)(a, b)
        assert memory_order(out, s.c) == output_memory(s, "cupy"), s


def test_numpy_einsum_layout_on_the_grid():
    for s in small_grid("einsum"):
        a, b = instantiate(s, np)
        assert memory_order(a, s.a) == (s.a_mem or s.a)
        out = call(s, np)(a, b)
        assert out.shape == s.c_shape
        assert memory_order(out, s.c) == output_memory(s, "numpy"), s


def test_step_is_canonical_and_checks_its_fields():
    dims = {"x": 2, "y": 4, "z": 2, "w": 2}
    s1 = make_step("tensordot", ["x", "y"], ["y", "z"], dims)
    s2 = make_step("tensordot", ["p", "q"], ["q", "r"], {"p": 2, "q": 4, "r": 2})
    assert s1 == s2 and hash(s1) == hash(s2)
    assert s1.contracted == (1,) and s1.keep_a == (0,) and s1.keep_b == (2,) and s1.batch == ()
    assert s1.flops == 16 and s1.axes == ((1,), (0,)) and s1.c_shape == (2, 2)
    e = make_step("einsum", ["x", "y"], ["y", "z"], dims, c=["x", "y", "z"])
    assert e.batch == (1,) and e.contracted == () and e.equation == "ab,bc->abc"
    assert make_step("einsum", ["x", "y"], ["y"], dims, a_mem=["x", "y"]).a_mem is None  # same as the axis order
    with pytest.raises(ValueError):
        Step("dot", (0,), (0,), (), (2,))
    with pytest.raises(ValueError):
        Step("einsum", (0, 1), (1,), (0,), (2, 2), a_mem=(0, 2))


def test_letters_sort_upper_case_first():
    """Both einsums sort subscripts by character; the executor's 27th label is 'A', which sorts before 'a'."""
    assert by_letter([0, 25, 26, 51]) == (26, 51, 0, 25)
    n = 28
    s = Step("einsum", tuple(range(n)), (27, 0, 1), tuple(range(2, 27)), (2,) * n)  # B = 'Aab', all contracted
    assert s.contracted == (0, 1, 27)
    # CuPy lays the result of a matmul out as (batch, B's kept, A's kept), each group by letter: 'A' first
    e = Step("einsum", (0, 27, 1), (1, 28), (0, 27, 28), (2,) * 29)
    assert output_memory(e, "cupy") == (28, 27, 0)
    # NumPy iterates 'ab,bc->ac' with c innermost (B's smallest stride), then b, then a: the result is (a, c)
    assert nditer_order(Step("einsum", (0, 1), (1, 2), (0, 2), (2, 2, 2))) == [2, 1, 0]


# ---------------------------------------------------------------- terms

def test_traversal_merges_adjacent_axes():
    dims = (2, 2, 2, 2)
    st = lambda mem: {x: 2 ** (len(mem) - 1 - i) for i, x in enumerate(mem)}
    assert traversal([0, 1, 2, 3], [st([0, 1, 2, 3])], dims) == (1, 16)
    assert traversal([2, 3, 0, 1], [st([0, 1, 2, 3])], dims) == (2, 4)  # two runs
    assert traversal([3, 2, 1, 0], [st([0, 1, 2, 3])], dims) == (4, 2)
    assert traversal([0, 1, 2, 3], [st([0, 1]), st([2, 3])], dims) == (2, 4)  # an outer product of two arrays
    assert traversal([], [], ()) == (1, 1)
    assert [d for d in range(16, 23) if wide(d)] == [18, 20, 21, 22]


def test_terms_of_known_steps():
    dims = {x: 2 for x in "abcdef"}
    # matrix product, nothing to move: no copy on either library
    s = make_step("tensordot", "ab", "bc", dims)
    for lib in ("numpy", "cupy"):
        t = terms(s, lib)
        assert path(s, lib) == "td.gemm" and t["td.gemm:copy"] == 0 and "copy:el" not in t
        assert t["gemm:in_el"] == 8 and t["gemm:out_el"] == 4 and t["td.gemm:axes"] == 6
    assert terms(s, "cupy")["gemm:flops"] == 8 and terms(s, "numpy")["gemm:flops_1t"] == 8
    # the contracted axis sits between A's kept ones: A is gathered (4 elements... 8 here), B is not
    s = make_step("tensordot", "abc", "bd", dims)
    t = terms(s, "cupy")
    assert t["td.gemm:copy"] == 1 and t["copy:el"] == 8 and "copy:el_wide" not in t
    assert terms(s, "numpy")["copy:iters"] == 8 / 2  # inner loop over the last kept axis only
    # nothing kept: an inner product; a 0-d operand: an element-wise product
    assert path(make_step("tensordot", "ab", "ab", dims), "numpy") == "td.inner"
    assert path(make_step("tensordot", "", "ab", dims), "cupy") == "td.scalar"
    # einsum routes
    assert path(make_step("einsum", "ab", "bc", dims), "numpy") == "es.nditer"
    assert path(make_step("einsum", "ab", "bc", dims), "cupy") == "es.matmul"
    assert path(make_step("einsum", "ab", "bc", dims, c="abc"), "cupy") == "es.mul"
    assert path(make_step("einsum", "abd", "bcd", dims, c="adc"), "cupy") == "es.bmatmul"
    assert path(make_step("einsum", "", "bc", dims), "cupy") == "es.scalar"
    t = terms(make_step("einsum", "abd", "bcd", dims, c="adc"), "cupy")
    assert t["bgemm:batch"] == 2 and t["bgemm:flops"] == 16
    t = terms(make_step("einsum", "ab", "ab", dims), "cupy")
    assert t["bgemm:dot_el"] == 8


def test_numpy_einsum_loop_shapes():
    from qctn.cost.terms import nditer_shape

    dims = {x: 2 for x in "abcdefgh"}
    # a matrix product: three axes, einsum's own loops, the summed label innermost
    it = nditer_shape(make_step("einsum", "ab", "bc", dims))
    assert it["d"] == 3 and it["inner"] == 2 and it["summed"] is False  # 'c' innermost: writes rows of 2
    t = terms(make_step("einsum", "ab", "bc", dims), "numpy")
    assert t["nditer:flops_w"] == 8 and t["nditer:rows"] == 4 and "nditer:fills" not in t
    # an outer product of contiguous arrays in the result's order: A's axes merge, B's merge
    it = nditer_shape(make_step("einsum", "abc", "def", dims))
    assert it["d"] == 2 and it["inner"] == 8 and it["fill"] == 64
    # one long inner product: a single merged, summed axis
    it = nditer_shape(make_step("einsum", "abcd", "abcd", dims))
    assert it == dict(d=1, inner=16, summed=True, fill=16)
    # a summed label in the middle of many axes: the buffered iterator, refilled every few elements
    s = make_step("einsum", "aebfcgdh", "ebcd", dims)  # A interleaves kept and summed axes
    it = nditer_shape(s)
    assert it["d"] >= 4 and it["fill"] <= 8
    t = terms(s, "numpy")
    assert t["nditer:fills"] == s.flops / it["fill"] and t["nditer:fills_nd"] == t["nditer:fills"] * it["d"]
    assert "nditer:rows" not in t and t["nditer:rows_buf"] == s.flops / it["inner"]


def test_cupy_einsum_result_is_a_view_that_the_next_step_copies():
    """'ab,bc->ac' on CuPy is laid out (c, a): used again as written, it has to be gathered first."""
    dims = {x: 2 for x in "abcde"}
    s = make_step("einsum", "ab", "bc", dims)
    assert output_memory(s, "cupy") == (2, 0) and output_memory(s, "numpy") == (0, 2)
    nxt = make_step("einsum", "ac", "ce", dims, a_mem="ca")
    assert terms(nxt, "cupy")["es.matmul:swap"] == 1  # groups adjacent, but in matmul's wrong order
    assert terms(make_step("einsum", "acd", "ce", dims, a_mem="cad"), "cupy")["es.matmul:copy"] == 0
    nxt = make_step("einsum", "adc", "ce", dims, a_mem="acd")  # the contracted axis between the kept ones
    t = terms(nxt, "cupy")
    assert t["es.matmul:copy"] == 1 and t["es.matmul:swap"] == 1  # A gathered; B = 'ce' is wanted as (e, c)
    assert t["copy:el"] == 8 + 4


# ---------------------------------------------------------------- model

def toy_model(device=True):
    host = {"td.gemm:call": 5e-5, "td.gemm:axes": 1e-6, "td.gemm:copy": 3e-5, "gemm:flops": 1e-12}
    dev = {"td.gemm:call": 4e-6, "gemm:flops": 5e-10, "copy:el": 3e-9} if device else {}
    return CostModel("cupy", host, dev)


def toy_steps(n=12, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k, a, b = (int(x) for x in rng.integers(1, 9, 3))
        dims = {("k", i): 2 for i in range(k)} | {("a", i): 2 for i in range(a)} | {("b", i): 2 for i in range(b)}
        la = [("a", i) for i in range(a)] + [("k", i) for i in range(k)]
        lb = [("k", i) for i in range(k)] + [("b", i) for i in range(b)]
        if rng.random() < 0.5:
            la = [la[i] for i in rng.permutation(len(la))]
        out.append(make_step("tensordot", la, lb, dims))
    return out


def test_pipeline_is_the_two_stage_recursion():
    rng = np.random.default_rng(1)
    for _ in range(20):
        h, w = rng.uniform(0, 1, 9), rng.uniform(0, 3, 9) * (rng.random(9) < 0.4)
        f = pipeline(h, w)
        ref, done = [], 0.0
        for k in range(9):
            done = max(done, h[: k + 1].sum()) + w[k]
            ref.append(done)
        assert np.allclose(f, ref)
        brute = max(h[: k + 1].sum() + w[k:].sum() for k in range(9))
        assert np.isclose(f[-1], brute)
    assert np.allclose(pipeline([1, 2, 3], [0, 0, 0]), [1, 3, 6])


def test_prediction_is_additive_over_steps():
    steps = toy_steps()
    # no device (a CPU backend): the plan is the sum of its steps, whatever the order
    m = toy_model(device=False)
    whole = m.predict_steps(steps)
    assert np.isclose(whole.seconds, sum(sum(m.step_cost(s)) for s in steps))
    assert np.isclose(whole.seconds, m.predict_steps(steps[:5]).seconds + m.predict_steps(steps[5:]).seconds)
    assert np.isclose(whole.seconds, m.predict_steps(steps[::-1]).seconds)
    assert np.allclose(whole.contributions, whole.host)
    # with a device: host and device times add up; the run time is between the larger sum and their total
    m = toy_model()
    p = m.predict_steps(steps)
    assert np.isclose(p.additive, m.predict_steps(steps[:5]).additive + m.predict_steps(steps[5:]).additive)
    assert max(p.host.sum(), p.device.sum()) <= p.seconds <= p.additive + 1e-15
    assert np.isclose(p.contributions.sum(), p.seconds)
    assert p.seconds <= m.predict_steps(steps[:5]).seconds + m.predict_steps(steps[5:]).seconds + 1e-15
    # a step's cost is the sum of its terms
    for s in steps[:3]:
        t = m.step_terms(s)
        assert np.allclose(m.step_cost(s), (sum(v[0] for v in t.values()), sum(v[1] for v in t.values())))


def test_predict_on_a_program_and_breakdown():
    prog, _ = program(qft(5), False)
    m = toy_model()
    p = m.steps(prog)
    assert len(p.host) == len(prog.ops) and np.isclose(m.predict(prog), p.seconds) and p.seconds > 0
    b = m.breakdown(prog)
    assert np.isclose(sum(b.values()), p.additive)
    assert list(b.values()) == sorted(b.values(), reverse=True)


def test_model_round_trips_through_json(tmp_path):
    m = toy_model()
    m.meta = dict(environment=dict(backend="cupy", device="toy"), statistic="mean")
    m.save(tmp_path / "cal.json")
    again = cost.load(tmp_path / "cal.json")
    assert again.library == m.library and again.host == m.host and again.device == m.device
    assert again.meta == m.meta
    steps = toy_steps()
    assert again.predict_steps(steps).seconds == m.predict_steps(steps).seconds
    assert cost.load(json.loads((tmp_path / "cal.json").read_text())).host == m.host
    with pytest.raises(ValueError):
        cost.load(dict(format="something else"))


# ---------------------------------------------------------------- calibration

def synthetic_measurement(prices_host, prices_device, backend, noise=0.0, seed=0):
    """A measurement in which every grid step takes exactly what the prices say (times a noise factor)."""
    rng = np.random.default_rng(seed)
    rows = []
    for kind in C.KINDS:
        for s in C.grid(kind, n_structure=160, n_size=80, max_log2_el=14, max_log2_flops=20):
            t = terms(s, backend)
            h = sum(v * prices_host.get(k, 0.0) for k, v in t.items()) * (1 + noise * rng.standard_normal())
            row = dict(kind=kind, step=C.step_to_json(s), status="ok", n=5, host=dict(mean=h, median=h, min=h),
                       tail=dict(mean=0.0, median=0.0, min=0.0))
            if backend == "cupy":
                d = sum(v * prices_device.get(k, 0.0) for k, v in t.items()) * (1 + noise * rng.standard_normal())
                row["device"] = dict(mean=d, median=d, min=d)
            rows.append(row)
    return dict(format=C.MEASUREMENT_FORMAT, environment=dict(backend=backend, device="synthetic"), dtype="complex64",
                protocol=dict(empty=dict(host=0.0, tail=0.0)), seconds=0.0, steps=rows)


def test_fit_recovers_known_prices_numpy():
    truth = {"td.gemm:call": 3e-6, "td.gemm:axes": 2e-7, "td.gemm:copy": 4e-7, "copy:el": 1e-9, "copy:iters": 8e-9,
             "gemm:flops_1t": 2e-10, "gemm:out_el": 1e-9, "td.inner:call": 4e-6, "dot:el": 1e-9,
             "td.scalar:call": 5e-6, "mul:el": 1e-9, "es.nditer:call": 1.5e-6, "es.nditer:axes": 1e-7,
             "nditer:flops_w": 3e-9, "nditer:flops_s": 1.5e-9, "nditer:rows": 3e-9, "nditer:rows_buf": 6e-9,
             "nditer:fills": 5e-8, "nditer:fills_nd": 2e-8}
    m = C.fit(synthetic_measurement(truth, {}, "numpy"))
    assert m.library == "numpy" and not m.device
    # a product by a 0-d array is one inner loop, so `td.scalar:call` and `mul:iters` are the same column
    const = m.host.get("td.scalar:call", 0.0) + m.host.get("mul:iters", 0.0)
    assert np.isclose(const, truth["td.scalar:call"], rtol=1e-6)
    for k, v in truth.items():
        if k != "td.scalar:call":
            assert np.isclose(m.host.get(k, 0.0), v, rtol=1e-6), k
    assert all(v < 1e-15 for k, v in m.host.items() if k not in truth and k != "mul:iters")
    # with 2% noise the prices move, the predictions stay within a few percent
    noisy = C.fit(synthetic_measurement(truth, {}, "numpy", noise=0.02))
    exact = CostModel("numpy", truth)
    steps = [s for kind in C.KINDS for s in small_grid(kind, seed=5)]
    rel = [noisy.step_cost(s)[0] / exact.step_cost(s)[0] - 1 for s in steps]
    assert np.median(np.abs(rel)) < 0.02 and np.max(np.abs(rel)) < 0.15


def test_fit_recovers_known_prices_with_a_device():
    host = {"td.gemm:call": 4e-5, "td.gemm:copy": 3e-5, "es.mul:call": 8e-5, "es.mul:axes": 1e-6,
            "es.matmul:call": 1.1e-4, "es.matmul:copy": 4e-5, "es.matmul:swap": 3e-5, "es.bmatmul:call": 1.2e-4,
            "es.scalar:call": 6e-5, "td.inner:call": 7e-5, "td.scalar:call": 2e-5}
    dev = {"td.gemm:call": 2e-6, "gemm:flops": 5e-13, "gemm:out_el": 8e-12, "copy:el": 2e-11, "mul:el": 1.5e-11,
           "es.mul:call": 2e-6, "bgemm:flops": 5e-13, "bgemm:batch": 2e-9, "es.matmul:call": 2e-6}
    m = C.fit(synthetic_measurement(host, dev, "cupy"))
    for k, v in host.items():
        assert np.isclose(m.host.get(k, 0.0), v, rtol=1e-6), k
    for k, v in dev.items():
        assert np.isclose(m.device.get(k, 0.0), v, rtol=1e-5), k


def test_grid_is_deterministic_and_covers_the_routes():
    for kind in C.KINDS:
        g = C.grid(kind)
        assert g == C.grid(kind) and g != C.grid(kind, seed=1)
        assert len(set(g)) == len(g) > 300
        assert [s.flops for s in g] == sorted(s.flops for s in g)
        assert max(s.size(s.a) for s in g) <= 2**26 and max(s.flops for s in g) <= 2**36
        assert any(s.flops > 2**30 for s in g) and sum(s.flops <= C.SMALL_FLOPS for s in g) >= 150
        for lib in ("numpy", "cupy"):
            routes = {path(s, lib) for s in g}
            want = {"td.gemm", "td.inner", "td.scalar"} if kind == "tensordot" else (
                {"es.nditer"} if lib == "numpy" else {"es.mul", "es.matmul", "es.bmatmul", "es.scalar"})
            assert routes == want
    es = C.grid("einsum")
    assert any(s.a_mem or s.b_mem for s in es) and any(4 in s.dims for s in es)
    assert sum("copy:el_wide" in terms(s, "cupy") for s in es) >= 5


def test_calibrate_on_numpy_and_reuse(tmp_path):
    """A real, tiny calibration on this machine: a few dozen steps, then prediction and a round trip."""
    model, m = C.calibrate("numpy", n_structure=24, n_size=12, max_log2_el=10, max_log2_flops=14, repeats=5,
                           min_repeats=2, step_budget=0.02)
    assert m["format"] == C.MEASUREMENT_FORMAT and m["environment"]["backend"] == "numpy"
    ok = [r for r in m["steps"] if r["status"] == "ok"]
    assert len(ok) > 40 and all(r["host"]["min"] > 0 and "device" not in r for r in ok)
    assert model.library == "numpy" and not model.device and model.host
    assert model.meta["grid_steps"]["ok"] == len(ok) and model.meta["environment"]["numpy"] == np.__version__
    for hyper in (False, True):
        prog, _ = program(qft(5), hyper)
        t = model.predict(prog)
        assert 1e-5 < t < 1.0  # a few hundred steps of a few microseconds each
        assert np.isclose(model.steps(prog).contributions.sum(), t)
    C.save_measurement(m, tmp_path / "m.json")
    refit = C.fit(C.load_measurement(tmp_path / "m.json"))
    assert refit.host == model.host
    model.save(tmp_path / "cal.json")
    prog, _ = program(ghz(8), True)
    assert cost.load(tmp_path / "cal.json").predict(prog) == model.predict(prog)


def test_command_line(tmp_path, capsys):
    from qctn.cost.__main__ import main

    out, raw = tmp_path / "cal.json", tmp_path / "raw.json"
    assert main(["calibrate", "--backend", "numpy", "--out", str(out), "--measurement", str(raw), "--n-structure",
                 "16", "--n-size", "8", "--max-log2-el", "9", "--max-log2-flops", "13", "--repeats", "3",
                 "--step-budget", "0.01"]) == 0
    assert cost.load(out).library == "numpy" and raw.exists()
    assert main(["fit", str(raw), "--out", str(tmp_path / "again.json"), "--stat", "median"]) == 0
    assert cost.load(tmp_path / "again.json").meta["statistic"] == "median"
    capsys.readouterr()
    assert main(["show", str(out)]) == 0
    assert "es.nditer:call" in capsys.readouterr().out


@needs_gpu
def test_calibrate_on_cupy():
    model, m = C.calibrate("cupy", n_structure=16, n_size=8, max_log2_el=10, max_log2_flops=14, repeats=3,
                           device_repeats=2, step_budget=0.02)
    ok = [r for r in m["steps"] if r["status"] == "ok"]
    assert ok and all("device" in r for r in ok) and m["protocol"]["blocker"]["seconds"] > 0
    assert model.library == "cupy" and model.device
    prog, _ = program(qft(5), True)
    p = model.steps(prog)
    assert 0 < p.host.sum() <= p.seconds <= p.additive
