"""Residual ranker: the tables the analyses share, from committed CSVs only.

- `plans(mode)`: one row per distinct timed plan of the open benchmark's reference session (s1): the measured
  time (`t`, the mean of 50 runs), the cost model's description of it (`results/rr_plans.csv`), the paper's
  features, the configurations that produced it, and whether one of the seven standard ones did (`std7`);
- `configs(mode)`: one row per circuit and generator configuration (repeat 0): planning seconds, the plan's
  hash and time (NaN if it could not be contracted), the plan's description;
- `release(mode)`: the release's plans as timed in the phase 4 full run (`results/rr_release_plans.csv`);
- `second_session()`, `noise_pairs()`: the benchmark's noise controls.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OK = ("ok", "budget")
STANDARD = ("mf", "gn", "minfill_mrs", "minfillbg_mrs", "fc", "tamaki", "jdrasil")
FLOP_BINS = ([0, 30, 33, 36, 39, np.inf], ["<2^30", "2^30-33", "2^33-36", "2^36-39", ">2^39"])


def _table(mode: str) -> pd.DataFrame:
    from qctn.rank.select import config_name

    t = pd.read_csv(RES / "bench_table.csv")
    t = t[t["mode"] == mode].copy()
    t["config"] = [config_name(g, lim) for g, lim in zip(t.generator, t.time_limit)]
    t["standard"] = t.generator.isin(STANDARD) & (t.time_limit.isna() | (t.time_limit >= 10))
    t["t"] = np.where(t.timing_status.isin(OK), t["mean"], np.nan)
    return t


def _described(mode: str) -> pd.DataFrame:
    p = pd.read_csv(RES / "rr_plans.csv")
    p = p[(p["mode"] == mode) & p.cm.notna()].drop(columns=["mode", "calibration", "error"], errors="ignore")
    p["log2_cm"] = np.log2(p.cm)
    p["flops"] = 2.0 ** p.log2_flops
    return p


def plans(mode: str = "hyper") -> pd.DataFrame:
    t = _table(mode)
    t = t[t.t.notna()]
    g = t.groupby(["circuit", "hash"], sort=False)
    d = g.agg(family=("family", "first"), tensors=("tensors", "first"), node=("node", "first"),
              session=("session", "first"), t=("t", "first"), n=("n", "first"), std=("std", "first"),
              t_median=("median", "first"), t_min=("min", "first"), std7=("standard", "max"),
              configs=("config", lambda s: "+".join(s)), is_mf=("generator", lambda s: bool((s == "mf").any()))).reset_index()
    d["se"] = d["std"] / np.sqrt(d.n)
    d = d.merge(_described(mode), on=["circuit", "hash"], how="inner")
    return d.sort_values(["circuit", "hash"]).reset_index(drop=True)


def configs(mode: str = "hyper") -> pd.DataFrame:
    t = _table(mode)
    keep = ["circuit", "family", "tensors", "config", "generator", "time_limit", "standard", "planning_s", "hash",
            "fallback", "status", "timing_status", "t", "node", "session"]
    d = t[keep].merge(_described(mode), on=["circuit", "hash"], how="left")
    return d.sort_values(["circuit", "config"]).reset_index(drop=True)


def release(mode: str = "hyper") -> pd.DataFrame:
    d = pd.read_csv(RES / "rr_release_plans.csv")
    d = d[(d["mode"] == mode) & d.max_cost.notna()].copy()
    d["hash"] = d.plan
    d["log2_cm"] = np.log2(d.cm)
    d["flops"] = 2.0 ** d.log2_flops
    d["session"] = d.node
    d["std7"] = d.generator.isin(STANDARD)
    return d.sort_values(["circuit", "plan"]).reset_index(drop=True)


def second_session(mode: str = "hyper") -> pd.DataFrame:
    """Per circuit and plan: the mean time in the second session (s2: other nodes, the same afternoon)."""
    T = pd.read_csv(RES / "bench_timings.csv")
    s2 = T[(T.tag == "s2") & (T["mode"] == mode) & (T.role == "plan") & T.status.isin(OK)]
    return s2[["circuit", "plan", "mean", "node"]].rename(columns={"plan": "hash", "mean": "t_s2", "node": "node_s2"})


def noise_pairs(mode: str = "hyper") -> np.ndarray:
    """Signed relative differences between two timings of the same plan in one block (the MinFill plan's three
    timings, and plans timed again under another generator's name)."""
    p = pd.read_csv(RES / "bench_noise_pairs.csv")
    return p[p.level.isin(["controls", "identical"]) & (p["mode"] == mode)].d.to_numpy(float)
