"""The benchmark format (`qctn.bench`) and the seeded random circuits. CPU only."""
import argparse
import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

from qctn import builders as B
from qctn.bench import (Dataset, from_ssa, make, network_hash, plan_hash, protocol, read_jsonl, stats, to_ssa,
                        validate, write_jsonl)
from qctn.bench.provenance import effective_seed, generator_version, host_class
from qctn.bench.records import FORMAT
from qctn.catalog import candidates
from qctn.execute import compile_plan, diagonal_groups, leaf_arrays, statevector
from qctn.plans import qxtools as qx
from qctn.plans.generators import generate
from qctn.tn import build

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


def _network(circ):
    tn = build(circ)
    return tn, leaf_arrays(circ, tn)


# ------------------------------------------------------------------------------------------------ seeds

def test_rqc_builds_are_identical_by_default():
    a, b = B.rqc(4, 5, 20), B.rqc(4, 5, 20)
    assert [g.name for g in a.gates] == [g.name for g in b.gates]
    (ta, xa), (tb, xb) = _network(a), _network(b)
    assert ta.tensors == tb.tensors and ta.dims == tb.dims
    assert all(np.array_equal(xa[t], xb[t]) for t in ta.tensors)
    assert [diagonal_groups(xa[t]) for t in ta.tensors] == [diagonal_groups(xb[t]) for t in tb.tensors]
    assert network_hash(ta, xa) == network_hash(tb, xb)
    assert [g.name for g in B.rqc(4, 5, 20, seed=B.RQC_SEED).gates] == [g.name for g in a.gates]


def test_rqc_seed_changes_gates_but_not_structure():
    a, b = B.rqc(4, 5, 20, seed=1), B.rqc(4, 5, 20, seed=2)
    assert [g.name for g in a.gates] != [g.name for g in b.gates]
    (ta, xa), (tb, xb) = _network(a), _network(b)
    assert ta.tensors == tb.tensors and ta.dims == tb.dims
    assert network_hash(ta, xa) != network_hash(tb, xb)  # T is diagonal, sqrt(X) and sqrt(Y) are not
    # dense results don't depend on the draw: same compiled plan
    lg = qx.line_graph(ta)
    steps = qx.order_to_contraction_plan(qx.min_fill(lg)[1], lg)
    pa, pb = compile_plan(ta, steps), compile_plan(tb, steps)
    assert pa.flops == pb.flops and pa.peak_elements == pb.peak_elements
    assert [(o.axes, o.out_shape) for o in pa.ops] == [(o.axes, o.out_shape) for o in pb.ops]


def test_catalog_passes_the_seed():
    c = candidates("RQC_4_5_20")[0]
    assert c.seed == B.RQC_SEED
    assert c.label() == "QXZoo create_RQC(rows=4,cols=5,depth=20,final_h=False)[no final H]"  # as before seeding
    assert c.params == dict(rows=4, cols=5, depth=20, final_h=False)
    assert [g.name for g in c.build().gates] == [g.name for g in candidates("RQC_4_5_20")[0].build().gates]
    d = candidates("RQC_4_5_20", seed=7)
    assert all(x.seed == 7 for x in d) and d[0].label().endswith("[seed=7]")
    assert [g.name for g in d[0].build().gates] == [g.name for g in B.rqc(4, 5, 20, seed=7).gates]
    assert [g.name for g in d[0].build().gates] != [g.name for g in c.build().gates]
    assert candidates("GHZ_100")[0].seed is None and candidates("GHZ_100", seed=7)[0].label() == \
        candidates("GHZ_100")[0].label()


# ------------------------------------------------------------------------------------------------ hashes

def test_hashes_are_stable():
    tn, arrays = _network(B.ghz(3))
    h = network_hash(tn, arrays)
    assert h == "2b5544fd2279dd2f"
    lg = qx.line_graph(tn)
    steps = qx.order_to_contraction_plan(qx.min_fill(lg)[1], lg)
    ssa = to_ssa(list(tn.tensors), steps)
    assert plan_hash(h, ssa) == "97187bc4e0e64450"
    # the hashed text is canonical JSON: sorted keys, no spaces
    text = b'{"network":"0000000000000000","ssa":[[0,1],[2,3]]}'
    assert plan_hash("0" * 16, [(0, 1), (2, 3)]) == hashlib.sha256(text).hexdigest()[:16] == "9e16df567dc25ed2"


def test_ssa_round_trip_and_plan_identity():
    tn, arrays = _network(B.qft(4))
    leaves = list(tn.tensors)
    lg = qx.line_graph(tn)
    steps = qx.order_to_contraction_plan(qx.min_fill(lg)[1], lg)
    ssa = to_ssa(leaves, steps)
    back = from_ssa(leaves, ssa)
    assert to_ssa(leaves, back) == ssa
    assert [(a, b) for a, b, _ in back if a in leaves and b in leaves] == \
        [(a, b) for a, b, _ in steps if a in leaves and b in leaves]
    # intermediate names don't matter, operand order and step order do
    renamed = {c: f"X{i}" for i, (_, _, c) in enumerate(steps)}
    other = [(renamed.get(a, a), renamed.get(b, b), renamed[c]) for a, b, c in steps]
    h = network_hash(tn, arrays)
    assert plan_hash(h, to_ssa(leaves, other)) == plan_hash(h, ssa)
    swapped = [(steps[0][1], steps[0][0], steps[0][2])] + steps[1:]
    assert plan_hash(h, to_ssa(leaves, swapped)) != plan_hash(h, ssa)
    assert plan_hash("f" * 16, ssa) != plan_hash(h, ssa)
    # both forms contract to the same amplitude
    from qctn.execute import contract_plan

    assert np.allclose(contract_plan(tn, back, arrays), contract_plan(tn, steps, arrays))
    with pytest.raises(ValueError):
        to_ssa(leaves, [(leaves[0], leaves[0], "I1")])
    with pytest.raises(ValueError):
        from_ssa(leaves, [[0, 1], [0, 2]])


# ------------------------------------------------------------------------------------------------ records

def _dataset(repeats=3):
    """GHZ_100's network with MinFill and Girvan-Newman plans and one timing each, plus a MinFill control."""
    c = candidates("GHZ_100")[0]
    circ = c.build()
    tn, arrays = _network(circ)
    leaves = list(tn.tensors)
    h = network_hash(tn, arrays)
    net = make("network", hash=h, circuit="GHZ_100", aliases=[], family=c.family, source=c.label(),
               params=dict(c.params), seed=c.seed, builder="qctn.builders/2", tensors=len(tn.tensors), qubits=100)
    plans, steps = [], {}
    for gen in ("mf", "gn"):
        g = generate(tn, gen)
        ssa = to_ssa(leaves, g.steps)
        ph = plan_hash(h, ssa)
        steps[ph] = ssa
        plans.append(make("plan", id=f"GHZ_100/{gen}/-/0", hash=ph, network=h, circuit="GHZ_100", generator=gen,
                          generator_version=generator_version(gen), seed=effective_seed(gen), time_limit=None,
                          repeat=0, planning_s=round(g.elapsed, 4), host=host_class(), steps=None, n_steps=len(ssa),
                          status="ok", fallback=False))
    timings = []
    for k, (p, role, control) in enumerate([(plans[0], "plan", "start"), (plans[1], "plan", None),
                                            (plans[0], "control", "end")]):
        timings.append(make("timing", plan=p["hash"], plan_id=p["id"], network=h, circuit="GHZ_100", role=role,
                            control=control, mode="hyper", dtype="complex64", backend="numpy",
                            versions=dict(numpy=np.__version__), device="cpu",
                            protocol=dict(warmup=1, repeats=repeats, timer="perf_counter"),
                            times=[0.001 * (i + 1) for i in range(repeats)], status="ok", session="t-1", position=k,
                            node="n1", gpu_index=None, calibration=None))
    return Dataset([net], plans, timings, steps)


def test_records_validate_and_round_trip(tmp_path):
    ds = _dataset()
    assert ds.validate() == []
    ds.save(tmp_path / "d")
    assert sorted(p.name for p in (tmp_path / "d").iterdir()) == ["networks.jsonl", "plans.jsonl", "steps.jsonl.gz",
                                                                 "timings.jsonl"]
    back = Dataset.load(tmp_path / "d")
    assert back.networks == ds.networks and back.plans == ds.plans and back.timings == ds.timings
    assert back.steps == ds.steps and back.validate() == []
    # a second save gives the same bytes (canonical JSON)
    back.save(tmp_path / "e")
    for name in ("networks.jsonl", "plans.jsonl", "timings.jsonl"):
        assert (tmp_path / "d" / name).read_bytes() == (tmp_path / "e" / name).read_bytes()
    write_jsonl(tmp_path / "x.jsonl.gz", ds.plans)
    assert read_jsonl(tmp_path / "x.jsonl.gz") == ds.plans
    t = ds.table()
    assert len(t) == 2 and set(t["mode"]) == {"hyper"} and t.n.tolist() == [3, 3]
    assert t["mean"].tolist() == pytest.approx([0.002, 0.002]) and t.timed_as.tolist() == [p["id"] for p in ds.plans]


def test_validator_finds_problems():
    ds = _dataset()
    r = dict(ds.plans[0])
    assert validate(r) == []
    assert validate({k: v for k, v in r.items() if k != "seed"}) == ["plan: seed is missing"]
    assert validate(dict(r, extra=1)) == ["plan: unknown field extra"]
    assert validate(dict(r, format=FORMAT + 1))
    assert validate(dict(r, repeat="0")) and validate(dict(r, hash=None)) and validate(dict(r, time_limit=0))
    assert validate(dict(r, steps=[[0, 1]], n_steps=1)) == ["plan: hash doesn't match the steps"]
    assert validate(dict(record="nothing"))
    t = dict(ds.timings[0])
    assert validate(dict(t, mode="sparse")) and validate(dict(t, role="x")) and validate(dict(t, control="late"))
    assert validate(dict(t, times=[0.1])) == ["timing: 1 times for 3 repeats with status ok"]
    assert validate(dict(t, times=[0.1, -1.0, 0.2])) and validate(dict(t, times=[0.1, float("nan"), 0.2]))
    assert validate(dict(t, times=[], status="oom")) == []
    with pytest.raises(ValueError):
        make("timing", **{k: v for k, v in t.items() if k not in ("record", "format", "node")})
    # links between records
    bad = copy.deepcopy(ds)
    bad.steps[bad.plans[0]["hash"]] = bad.steps[bad.plans[1]["hash"]]
    assert any("steps don't hash" in p for p in bad.validate())
    bad = copy.deepcopy(ds)
    bad.steps.pop(bad.plans[1]["hash"])
    assert any("no steps" in p for p in bad.validate())
    bad = copy.deepcopy(ds)
    bad.timings[1]["plan_id"] = "GHZ_100/fc/10s/0"
    assert any("unknown plan id" in p for p in bad.validate())
    bad = copy.deepcopy(ds)
    bad.timings[2]["position"] = 0
    assert any("repeats in session" in p for p in bad.validate())
    bad = copy.deepcopy(ds)
    bad.plans[0]["network"] = "0" * 16
    assert any("unknown network" in p for p in bad.validate())


def test_stats():
    s = stats([3.0, 1.0, 2.0, 6.0])
    assert s == dict(n=4, mean=3.0, median=2.5, min=1.0, std=pytest.approx(np.std([3, 1, 2, 6], ddof=1)))
    assert stats([])["n"] == 0 and np.isnan(stats([])["mean"])


# ------------------------------------------------------------------------------------------------ protocol

def _p(gen, h, limit=None, rep=0):
    return dict(id=f"c/{gen}/{limit}/{rep}", generator=gen, hash=h, time_limit=limit, repeat=rep)


def test_block_order_and_duplicates():
    plans = [_p("jdrasil", "j", 10.0), _p("fc", "a", 10.0), _p("mf", "m"), _p("gn", "g"), _p("minfill_mrs", "m", 10.0),
             _p("fc", "a", 1.0), _p("tamaki", "m", 0.1), _p("tamaki", "t", 10.0), _p("jdrasil", "x", 10.0, rep=1),
             _p("minfillbg_mrs", None, 10.0), _p("jdrasil", "a", 1.0)]
    d = protocol.distinct([p for p in plans if p["repeat"] == 0])
    assert [p["id"] for p in d] == ["c/mf/None/0", "c/gn/None/0", "c/fc/10.0/0", "c/tamaki/10.0/0", "c/jdrasil/10.0/0"]
    dups = protocol.duplicates(plans)
    # fc at 1 s is fc's own plan again; copies of the MinFill plan come last
    assert [p["id"] for p in dups] == ["c/jdrasil/1.0/0", "c/minfill_mrs/10.0/0", "c/tamaki/0.1/0"]
    assert [p["id"] for p in protocol.duplicates(plans, limit=1)] == ["c/jdrasil/1.0/0"]
    block = protocol.block_order(d, dups, seed=5)
    assert block == protocol.block_order(d, dups, seed=5)
    assert [x for x in block if x[2]] == [(d[0], "plan", "start"), (d[0], "control", "mid"), (d[0], "control", "end")]
    assert block[0][2] == "start" and block[-1][2] == "end" and block[5][2] == "mid" and len(block) == 10
    assert sorted(p["id"] for p, role, _ in block if role == "duplicate") == sorted(p["id"] for p in dups)
    assert {p["id"] for p, role, c in block if role == "plan"} == {p["id"] for p in d}
    orders = {tuple(p["id"] for p, _, _ in protocol.block_order(d, dups, seed=s)) for s in range(8)}
    assert len(orders) > 1
    assert [r for _, r, _ in protocol.block_order(d[1:], [], seed=0)] == ["plan"] * 4  # no MinFill plan: no controls
    assert protocol.stable_seed("a", "hyper", "s1") == protocol.stable_seed("a", "hyper", "s1") != \
        protocol.stable_seed("a", "hyper", "s2")


def test_timing_run_on_cpu(tmp_path):
    """`bench_time.run_circuit` with the NumPy backend: a block with controls and a duplicate, valid records."""
    import bench_time
    from p4full_timing import fit_coefficients

    c = candidates("QFT_5")[0]
    circ = c.build()
    tn, arrays = _network(circ)
    leaves = list(tn.tensors)
    h = network_hash(tn, arrays)
    net = make("network", hash=h, circuit="QFT_5", aliases=[], family=c.family, source=c.label(),
               params=dict(c.params), seed=None, builder="qctn.builders/2", tensors=len(tn.tensors))
    lg = qx.line_graph(tn)
    plans, steps = [], {}
    for gen, lim in (("mf", None), ("gn", None), ("minfill_mrs", 10.0)):  # the third stands for a MinFill fallback
        g = generate(tn, "gn" if gen == "gn" else "mf", lg=lg)
        ssa = to_ssa(leaves, g.steps)
        ph = plan_hash(h, ssa)
        steps[ph] = ssa
        cost = {}
        for mode in ("hyper", "dense"):
            p = compile_plan(tn, g.steps, hyper=(mode == "hyper"), arrays=arrays)
            cost[mode] = dict(ops=len(p.ops), log2_flops=float(np.log2(p.flops)), max_rank=max(p.reduced_ranks),
                              log2_peak_gb=float(np.log2(p.peak_bytes(8) / 2**30)))
        plans.append(make("plan", id=f"QFT_5/{gen}/{lim}/0", hash=ph, network=h, circuit="QFT_5", generator=gen,
                          generator_version="test", seed=None, time_limit=lim, repeat=0, planning_s=0.01,
                          host="test", steps=None, n_steps=len(ssa), status="ok", cost=cost))
    ds = Dataset([net], plans, [], steps)
    a = argparse.Namespace(session="s1", backend="numpy", warmup=1, repeats=3, budget=600.0, max_run=600.0,
                           max_gb=15.0, max_dups=3, calibration="calib/test.json")
    env = dict(session="s1-test", node="n1", versions=dict(numpy=np.__version__), device=dict(model="cpu", index=None))
    row = dict(circuit="QFT_5", source=c.label(), sample=True, aliases="")
    (tmp_path / "h").mkdir()
    res = bench_time.run_circuit(row, plans, net, ds, a, fit_coefficients(), env, [0], tmp_path)
    recs = read_jsonl(tmp_path / "QFT_5.jsonl")
    # per mode: MinFill x3 and gn; in the hyperindex block also the duplicate under minfill_mrs
    assert res["timed"] == len(recs) == 9
    ds.timings = recs
    assert ds.validate() == []
    amp = statevector(circ)[0]
    for mode, dup in (("hyper", ["duplicate"]), ("dense", [])):
        r = [x for x in recs if x["mode"] == mode]
        assert [x["control"] for x in r if x["control"]] == ["start", "mid", "end"]
        assert sorted(x["role"] for x in r) == ["control", "control"] + dup + ["plan", "plan"]
        assert all(x["status"] == "ok" and len(x["times"]) == 3 and x["calibration"] == "calib/test.json" for x in r)
        assert all(abs(complex(*x["result"]) - amp) < 1e-5 for x in r)
    assert [x["position"] for x in recs] == list(range(9))
    only = bench_time.run_circuit(dict(row, circuit="QFT_5"), plans, net, ds, a, fit_coefficients(), env, [0],
                                  tmp_path / "h", modes=("hyper",))
    assert only["timed"] == 5 and {x["mode"] for x in read_jsonl(tmp_path / "h" / "QFT_5.jsonl")} == {"hyper"}
    dup = next(x for x in recs if x["role"] == "duplicate")
    assert dup["plan_id"] == "QFT_5/minfill_mrs/10.0/0" and dup["plan"] == plans[0]["hash"]
    t = ds.table()
    assert len(t) == 6 and t.same_as.tolist() == [plans[0]["id"]] * 2 + [plans[1]["id"]] * 2 + [plans[0]["id"]] * 2
    # a changed network is refused
    bad = bench_time.run_circuit(row, plans, dict(net, hash="0" * 16), ds, a, fit_coefficients(), env, [0], tmp_path)
    assert "differs" in bad["error"]
