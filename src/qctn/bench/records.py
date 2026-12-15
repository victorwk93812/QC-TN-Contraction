"""Records of the benchmark: schema, content hashes, validation, files.

A dataset is a directory with

- `networks.jsonl`: one `network` record per tensor network;
- `plans.jsonl`: one `plan` record per run of a generator (two runs that give the same plan are two records with
  the same `hash`);
- `steps.jsonl.gz`: the step list of every distinct plan, `{"hash": ..., "ssa": [[i, j], ...]}`;
- `timings.jsonl`: one `timing` record per timed execution (all repeats of one plan in one mode, back to back).

Hashes are the first 16 hex digits of the SHA-256 of a canonical JSON text (sorted keys, no spaces):

- network: its tensors' index lists in order, the index dimensions, and for each tensor the groups of axes along
  which it is diagonal (QXTns' hyperindex groups). That fixes what every plan costs in dense and in hyperindex
  form. It does not cover the tensors' values beyond that (two random circuits that differ only in which
  non-diagonal gate was drawn hash alike); the seed is in the record, and timings record the amplitude.
- plan: the network's hash and the steps in SSA form. Leaves are numbered 0..n-1 in the network's order and step
  k makes tensor n + k, so the hash doesn't depend on how intermediates are named; it does depend on the order of
  the steps and of the two operands, which the executor follows.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

FORMAT = 1
MODES = ("hyper", "dense")
ROLES = ("plan", "control", "duplicate")
CONTROLS = ("start", "mid", "end")

_STR, _NUM, _INT, _BOOL, _LIST, _DICT = (str,), (int, float), (int,), (bool,), (list,), (dict,)
_OPT = (type(None),)
# field -> (accepted types, required)
SCHEMA: dict[str, dict[str, tuple[tuple, bool]]] = {
    "network": {
        "hash": (_STR, True),  # content hash, see above
        "circuit": (_STR, True),  # the name it goes by
        "aliases": (_LIST, False),  # other circuit names with this network
        "family": (_STR, True),
        "source": (_STR, True),  # generator or file it is built from (a `qctn.catalog` label)
        "params": (_DICT, True),
        "seed": (_INT + _OPT, True),  # of the circuit's random gate draws; null if it has none
        "builder": (_STR, True),  # code that built it, with its version
        "tensors": (_INT, True),
        "qubits": (_INT, False),
        "bonds": (_INT, False),
    },
    "plan": {
        "id": (_STR, True),  # unique: <circuit>/<generator>/<time limit>/<repeat>
        "hash": (_STR + _OPT, True),  # null if the run gave no plan
        "network": (_STR, True),  # network hash
        "circuit": (_STR, True),
        "generator": (_STR, True),
        "generator_version": (_STR, True),  # code or solver commit
        "seed": (_INT + _OPT, True),  # null for a deterministic generator
        "time_limit": (_NUM + _OPT, True),  # seconds before the solver is stopped; null without a limit
        "repeat": (_INT, True),  # 0, or 1, 2, ... for repeated runs of the same configuration
        "planning_s": (_NUM + _OPT, True),  # wall time of the generator, from the bond graph to the step list
        "host": (_STR, True),  # class of machine it ran on, not a hostname
        "steps": (_LIST + _OPT, True),  # SSA pairs, or null: look the hash up in steps.jsonl.gz
        "n_steps": (_INT + _OPT, True),
        "status": (_STR, True),  # "ok" or "skipped: ..." / "error: ..."
        "fallback": (_BOOL, False),  # the solver gave no decomposition and MinFill's order was used
        "cost": (_DICT, False),  # compiled sizes per mode: ops, log2_flops, max_rank, peak_gb
        "meta": (_DICT, False),  # generator-specific: solver seconds, stopped, return code, width, load
    },
    "timing": {
        "plan": (_STR, True),  # plan hash
        "plan_id": (_STR, True),  # the plan record it was timed as
        "network": (_STR, True),
        "circuit": (_STR, True),
        "role": (_STR, True),  # plan | control (the MinFill plan again) | duplicate (same plan, other name)
        "control": (_STR + _OPT, False),  # start | mid | end for the MinFill plan's three timings
        "mode": (_STR, True),  # hyper | dense
        "dtype": (_STR, True),
        "backend": (_STR, True),
        "versions": (_DICT, True),  # library versions
        "device": (_STR, True),  # device model
        "protocol": (_DICT, True),  # warmup, repeats, timer
        "times": (_LIST, True),  # seconds, every measured repeat
        "warmup_times": (_LIST, False),
        "status": (_STR, True),  # ok | oom | slow | budget | skipped: ... | error: ...
        "session": (_STR, True),  # one process on one device
        "position": (_INT, True),  # order within the session, from 0
        "block_position": (_INT, False),  # order within the circuit's block
        "node": (_STR, True),
        "gpu_index": (_INT + _STR + _OPT, True),
        "device_state": (_DICT, False),  # the device before the block: utilisation, memory, clock, other processes
        "result": (_LIST + _OPT, False),  # [re, im] of the contracted amplitude
        "program": (_DICT, False),  # compiled size: ops, log2_flops, peak_gb, max_rank
        "calibration": (_STR + _OPT, True),  # pointer to a calibration of this device and session, or null
    },
}


# ------------------------------------------------------------------------------------------------ hashes

def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()[:16]


def index_name(ix: tuple) -> str:
    """`("Qubit3", 2)` -> `Qubit3'2`, `("v", 7)` -> `v7` (as `TensorNetwork.cotengra_inputs`)."""
    return f"v{ix[1]}" if ix[0] == "v" else f"{ix[0]}'{ix[1]}"


def network_content(tn, arrays) -> dict:
    """What the network hash covers. `arrays`: the leaf values (`qctn.execute.leaf_arrays`)."""
    from qctn.execute.tensors import diagonal_groups

    return {
        "tensors": [[index_name(i) for i in ixs] for ixs in tn.tensors.values()],
        "dims": {index_name(i): int(d) for i, d in tn.dims.items()},
        "groups": [sorted(sorted(g) for g in diagonal_groups(arrays[t])) for t in tn.tensors],
    }


def network_hash(tn, arrays) -> str:
    return digest(network_content(tn, arrays))


def to_ssa(leaves: Sequence[str], steps: Iterable[tuple[str, str, str]]) -> list[list[int]]:
    """Named steps (a, b, c) to SSA pairs: leaf k of `leaves` is k, step k makes len(leaves) + k."""
    pos = {t: i for i, t in enumerate(leaves)}
    if len(pos) != len(leaves):
        raise ValueError("leaf names repeat")
    n = len(leaves)
    out = []
    for k, (a, b, c) in enumerate(steps):
        if a not in pos or b not in pos or a == b:
            raise ValueError(f"step {k + 1}: {a} or {b} is not a live tensor")
        out.append([pos.pop(a), pos.pop(b)])
        if c in pos:
            raise ValueError(f"step {k + 1}: result name {c} is live already")
        pos[c] = n + k
    return out


def from_ssa(leaves: Sequence, ssa: Iterable[Sequence[int]]) -> list[tuple[str, str, str]]:
    """SSA pairs back to named steps; intermediates are named `I1`, `I2`, ... in step order."""
    names = [str(x) for x in leaves]
    n = len(names)
    used: set[int] = set()
    out = []
    for k, (i, j) in enumerate(ssa):
        if not (0 <= i < n + k and 0 <= j < n + k) or i == j or i in used or j in used:
            raise ValueError(f"step {k + 1}: ({i}, {j}) doesn't name two live tensors")
        used.update((i, j))
        names.append(f"I{k + 1}")
        out.append((names[i], names[j], names[-1]))
    return out


def plan_hash(network: str, ssa: Sequence[Sequence[int]]) -> str:
    return digest({"network": network, "ssa": [[int(i), int(j)] for i, j in ssa]})


# ------------------------------------------------------------------------------------------------ validation

def validate(rec: dict) -> list[str]:
    """Problems with one record (empty list: valid)."""
    kind = rec.get("record")
    if kind not in SCHEMA:
        return [f"record is {kind!r}, not one of {sorted(SCHEMA)}"]
    out = []
    if rec.get("format") != FORMAT:
        out.append(f"format is {rec.get('format')!r}, not {FORMAT}")
    spec = SCHEMA[kind]
    for k, (types, required) in spec.items():
        if k not in rec:
            if required:
                out.append(f"{kind}: {k} is missing")
        elif not isinstance(rec[k], types) or (isinstance(rec[k], bool) and bool not in types):
            out.append(f"{kind}: {k} is {type(rec[k]).__name__}")
    for k in rec:
        if k not in spec and k not in ("record", "format"):
            out.append(f"{kind}: unknown field {k}")
    if out:
        return out
    if kind == "plan":
        if (rec["status"] == "ok") != (rec["hash"] is not None):
            out.append("plan: hash must be set exactly when status is ok")
        if rec["steps"] is not None:
            if rec["n_steps"] != len(rec["steps"]):
                out.append("plan: n_steps differs from the step list")
            elif rec["hash"] != plan_hash(rec["network"], rec["steps"]):
                out.append("plan: hash doesn't match the steps")
        if rec["time_limit"] is not None and rec["time_limit"] <= 0:
            out.append("plan: time_limit must be positive")
    if kind == "timing":
        if rec["mode"] not in MODES:
            out.append(f"timing: mode {rec['mode']!r}")
        if rec["role"] not in ROLES:
            out.append(f"timing: role {rec['role']!r}")
        if rec.get("control") not in (None,) + CONTROLS:
            out.append(f"timing: control {rec.get('control')!r}")
        if not all(isinstance(t, _NUM) and not isinstance(t, bool) and math.isfinite(t) and t >= 0
                   for t in rec["times"]):
            out.append("timing: times must be non-negative numbers")
        p = rec["protocol"]
        if not all(isinstance(p.get(k), int) for k in ("warmup", "repeats")):
            out.append("timing: protocol needs warmup and repeats")
        elif rec["status"] == "ok" and len(rec["times"]) != p["repeats"]:
            out.append(f"timing: {len(rec['times'])} times for {p['repeats']} repeats with status ok")
    return out


def check(rec: dict) -> dict:
    problems = validate(rec)
    if problems:
        raise ValueError("; ".join(problems))
    return rec


def make(kind: str, **fields) -> dict:
    """A validated record of `kind`."""
    return check({"record": kind, "format": FORMAT, **fields})


# ------------------------------------------------------------------------------------------------ files

def _open(path: Path, mode: str):
    return gzip.open(path, mode + "t", encoding="utf-8") if str(path).endswith(".gz") else open(path, mode)


def read_jsonl(path) -> list[dict]:
    with _open(Path(path), "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records: Iterable[dict]) -> int:
    n = 0
    with _open(Path(path), "w") as f:
        for r in records:
            f.write(canonical(r) + "\n")
            n += 1
    return n


def stats(times: Sequence[float]) -> dict:
    """Mean (the benchmark's statistic), median, min, sample standard deviation and count of the repeats."""
    t = sorted(float(x) for x in times)
    n = len(t)
    if not n:
        return dict(n=0, mean=math.nan, median=math.nan, min=math.nan, std=math.nan)
    mean = sum(t) / n
    med = t[n // 2] if n % 2 else 0.5 * (t[n // 2 - 1] + t[n // 2])
    std = math.sqrt(sum((x - mean) ** 2 for x in t) / (n - 1)) if n > 1 else math.nan
    return dict(n=n, mean=mean, median=med, min=t[0], std=std)


class Dataset:
    """A benchmark directory, loaded. `steps` maps a plan hash to its SSA step list."""

    FILES = dict(networks="networks.jsonl", plans="plans.jsonl", timings="timings.jsonl", steps="steps.jsonl.gz")

    def __init__(self, networks=(), plans=(), timings=(), steps=None):
        self.networks = list(networks)
        self.plans = list(plans)
        self.timings = list(timings)
        self.steps: dict[str, list] = dict(steps or {})

    @classmethod
    def load(cls, directory) -> "Dataset":
        d = Path(directory)
        got = {k: (read_jsonl(d / f) if (d / f).exists() else []) for k, f in cls.FILES.items()}
        return cls(got["networks"], got["plans"], got["timings"], {r["hash"]: r["ssa"] for r in got["steps"]})

    def save(self, directory) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl(d / self.FILES["networks"], self.networks)
        write_jsonl(d / self.FILES["plans"], self.plans)
        write_jsonl(d / self.FILES["timings"], self.timings)
        write_jsonl(d / self.FILES["steps"], ({"hash": h, "ssa": s} for h, s in sorted(self.steps.items())))

    def steps_of(self, plan: dict) -> list | None:
        """A plan record's SSA steps, inline or from the steps file."""
        return plan["steps"] if plan.get("steps") is not None else self.steps.get(plan["hash"])

    def validate(self) -> list[str]:
        """Problems in the records and in the links between them."""
        out = []
        for kind, recs in (("network", self.networks), ("plan", self.plans), ("timing", self.timings)):
            for i, r in enumerate(recs):
                if r.get("record") != kind:
                    out.append(f"{kind}s[{i}]: record is {r.get('record')!r}")
                out += [f"{kind}s[{i}]: {p}" for p in validate(r)]
        if out:
            return out
        nets = {n["hash"]: n for n in self.networks}
        if len(nets) != len(self.networks):
            out.append("network hashes repeat")
        ids = [p["id"] for p in self.plans]
        if len(set(ids)) != len(ids):
            out.append("plan ids repeat")
        by_id = {p["id"]: p for p in self.plans}
        for p in self.plans:
            net = nets.get(p["network"])
            if net is None:
                out.append(f"plan {p['id']}: unknown network {p['network']}")
                continue
            if p["hash"] is None:
                continue
            ssa = self.steps_of(p)
            if ssa is None:
                out.append(f"plan {p['id']}: no steps for {p['hash']}")
            elif plan_hash(p["network"], ssa) != p["hash"]:
                out.append(f"plan {p['id']}: steps don't hash to {p['hash']}")
            elif p["n_steps"] != len(ssa):
                out.append(f"plan {p['id']}: n_steps differs from the step list")
            else:
                try:
                    from_ssa(range(net["tensors"]), ssa)
                except ValueError as e:
                    out.append(f"plan {p['id']}: {e}")
        seen = set()
        for i, t in enumerate(self.timings):
            p = by_id.get(t["plan_id"])
            if p is None:
                out.append(f"timings[{i}]: unknown plan id {t['plan_id']}")
            elif p["hash"] != t["plan"] or p["network"] != t["network"]:
                out.append(f"timings[{i}]: plan or network hash differs from plan {t['plan_id']}")
            key = (t["session"], t["position"])
            if key in seen:
                out.append(f"timings[{i}]: position {t['position']} repeats in session {t['session']}")
            seen.add(key)
        return out

    def table(self, sessions: Sequence[str] | None = None):
        """One row per plan record and mode: generator, time limit, planning seconds, and the statistics of
        the plan's timing (role `plan`: the first timing of that hash in a session). `sessions` restricts the
        timings to those sessions; by default the earliest session by name wins. Plans never timed have NaN
        statistics. `same_as` is the id of the first plan record with the same hash."""
        import pandas as pd

        first: dict[tuple, dict] = {}
        for t in sorted(self.timings, key=lambda t: (t["session"], t["position"])):
            if t["role"] == "plan" and (sessions is None or t["session"] in sessions):
                first.setdefault((t["plan"], t["mode"]), t)
        modes = sorted({m for _, m in first}, key=MODES.index) or ["hyper"]
        owner: dict[str, str] = {}
        rows = []
        for p in self.plans:
            base = {k: p[k] for k in ("circuit", "generator", "time_limit", "repeat", "planning_s", "hash",
                                      "network", "status", "n_steps", "host", "seed")}
            base.update(plan_id=p["id"], fallback=p.get("fallback"),
                        same_as=owner.setdefault(p["hash"], p["id"]) if p["hash"] else None)
            for m in modes:
                t = first.get((p["hash"], m))
                row = dict(base, mode=m)
                if t is not None:
                    row.update(timing_status=t["status"], timed_as=t["plan_id"], session=t["session"],
                               node=t["node"], **stats(t["times"]))
                rows.append(row)
        return pd.DataFrame(rows)
