"""The timing protocol: what is timed, in which order, with which controls.

Per plan: complex64, one warm-up and 50 measured runs between CUDA events, every run's time kept; the mean is the
statistic, median and min are reported with it (`qctn.execute.time_program`).

Per circuit, all plans run back to back in one process on one device (a block). Three controls are part of it:

- the MinFill plan is timed at the start, in the middle and at the end of the block, so drift within a block
  is measured on every circuit;
- plans are timed once per distinct step list; on sampled circuits a plan that several generators produced is
  timed again under each further generator's name (`duplicates`), so the spread between identical plans is
  measured;
- the plans between the controls run in a seeded random order, so a generator's place in the block doesn't
  follow from its name.
"""
from __future__ import annotations

import hashlib
import random
from typing import Sequence

DTYPE = "complex64"
PROTOCOL = dict(warmup=1, repeats=50, timer="cuda_event", statistic="mean")
# order in which a circuit's plan records are considered: the first record of a hash is the one it is timed as
GENERATOR_ORDER = ("mf", "gn", "minfill_mrs", "minfillbg_mrs", "fc", "tamaki", "jdrasil")
CONTROL_GENERATOR = "mf"


def stable_seed(*parts) -> int:
    """A seed that depends only on `parts` (Python's `hash` is salted per process)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def plan_sort_key(p: dict):
    """Repeat 0 first; the 10 s (and unlimited) runs before the shorter limits; generators in the paper's order."""
    lim = p["time_limit"]
    g = p["generator"]
    return (p["repeat"], -(lim if lim is not None else float("inf")),
            GENERATOR_ORDER.index(g) if g in GENERATOR_ORDER else len(GENERATOR_ORDER), g)


def distinct(plans: Sequence[dict]) -> list[dict]:
    """The plan records to time: the first record of each hash, in `plan_sort_key` order."""
    seen, out = set(), []
    for p in sorted((p for p in plans if p["hash"]), key=plan_sort_key):
        if p["hash"] not in seen:
            seen.add(p["hash"])
            out.append(p)
    return out


def duplicates(plans: Sequence[dict], limit: int | None = None, repeat: int = 0) -> list[dict]:
    """Plan records whose plan another generator's record already stands for: one per further generator and
    hash (the first by `plan_sort_key`), at most `limit` of them. Runs of the same generator at other time
    limits are not counted as duplicates. Copies of the MinFill plan (mostly solvers that fell back to it) come
    last, since that plan is timed three times in any case."""
    owner: dict[str, set] = {}
    out = []
    mf = None
    for p in sorted((p for p in plans if p["hash"] and p["repeat"] == repeat), key=plan_sort_key):
        gens = owner.setdefault(p["hash"], set())
        if gens and p["generator"] not in gens:
            out.append(p)
        gens.add(p["generator"])
        if p["generator"] == CONTROL_GENERATOR and mf is None:
            mf = p["hash"]
    out.sort(key=lambda p: p["hash"] == mf)  # stable: the order within each group stays
    return out if limit is None else out[:limit]


def block_order(plans: Sequence[dict], extra: Sequence[dict] = (), seed: int = 0) -> list[tuple[dict, str, str | None]]:
    """The block of one circuit: (plan record, role, control) in timing order.

    `plans`: the distinct plans (`distinct`); `extra`: records to time again under their own name
    (`duplicates`). The MinFill plan comes first (role `plan`, control `start`), again in the middle and at the
    end (role `control`); the others are shuffled with `seed`. Without a MinFill plan there are no controls."""
    mf = next((p for p in plans if p["generator"] == CONTROL_GENERATOR), None)
    rest = [(p, "plan", None) for p in plans if p is not mf] + [(p, "duplicate", None) for p in extra]
    random.Random(seed).shuffle(rest)
    if mf is None:
        return rest
    half = (len(rest) + 1) // 2
    return [(mf, "plan", "start")] + rest[:half] + [(mf, "control", "mid")] + rest[half:] + [(mf, "control", "end")]
