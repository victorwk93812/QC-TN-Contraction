"""Larger circuits: what a timing with fewer than 50 repeats resolves.

    PYTHONPATH=src .venv/bin/python experiments/bl_protocol.py [--probes results/bl_probes.csv]

The standard protocol is 1 warm-up + 50 repeats. For a contraction of seconds that is minutes per plan, so the
long plans get fewer repeats (`bl_core.repeats_for`: as many as fit in a cap of measured seconds, at least 5).
This script measures, on the open benchmark's timings (`results/bench_v1`, 50 repeats each, hyperindex mode),
what the first k repeats would have given:

- `results/bl_protocol.csv`, per time band and k: the spread between two timings of the same plan in one block
  (the MinFill plan's three timings, pairwise, |a - b| / mean, each a mean of the first k repeats): median, 90th
  and 95th percentile. The 95th percentile is the difference between two plans that the benchmark calls
  resolved. Also how far the mean of the first k repeats is from the mean of all 50, and the relative standard
  error of a k-run mean.
- `results/bl_protocol_rule.csv`: the rule applied to run times from 0.5 to 60 s: repeats, seconds per plan,
  and the resolution to expect (from the band the run time falls in; above the benchmark's longest plans, the
  slowest band).

With `--probes`, the per-run spread of the probes (plans of seconds) is printed next to the benchmark's.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402

KS = (3, 5, 10, 20, 50)
BANDS = ((0.0, 0.1, "< 0.1 s"), (0.1, 0.3, "0.1-0.3 s"), (0.3, 1.0, "0.3-1 s"), (1.0, 1e9, ">= 1 s"))


def band(t: float) -> str:
    return next(name for lo, hi, name in BANDS if lo <= t < hi)


def controls(ds) -> list[dict]:
    """The MinFill plan's timings per block: {circuit, session, times: [array per control]}."""
    by: dict[tuple, list] = {}
    for t in ds.timings:
        if t["mode"] == "hyper" and t.get("control") and t["status"] == "ok" and len(t["times"]) == 50:
            by.setdefault((t["circuit"], t["session"]), []).append(np.array(t["times"]))
    return [dict(circuit=c, session=s, times=v) for (c, s), v in by.items() if len(v) >= 2]


def table(ds) -> pd.DataFrame:
    rows = []
    blocks = controls(ds)
    every = [np.array(t["times"]) for t in ds.timings
             if t["mode"] == "hyper" and t["status"] == "ok" and len(t["times"]) == 50]
    for lo, hi, name in BANDS:
        bl = [b for b in blocks if lo <= np.mean([x.mean() for x in b["times"]]) < hi]
        ev = [x for x in every if lo <= x.mean() < hi]
        for k in KS:
            pairs = [abs(x[:k].mean() - y[:k].mean()) / ((x[:k].mean() + y[:k].mean()) / 2)
                     for b in bl for x, y in itertools.combinations(b["times"], 2)]
            first = [abs(x[:k].mean() / x.mean() - 1) for x in ev]
            se = [x[:k].std(ddof=1) / np.sqrt(k) / x[:k].mean() for x in ev]
            q = lambda v, p: float(np.percentile(v, p)) if len(v) else float("nan")  # noqa: E731
            rows.append(dict(band=name, k=k, blocks=len(bl), pairs=len(pairs), pair_median=q(pairs, 50),
                             pair_p90=q(pairs, 90), pair_p95=q(pairs, 95), timings=len(ev),
                             first_k_vs_50_median=q(first, 50), first_k_vs_50_p95=q(first, 95),
                             se_median=q(se, 50), se_p95=q(se, 95)))
    return pd.DataFrame(rows)


def rule(tab: pd.DataFrame, cap: float, lo: int) -> pd.DataFrame:
    rows = []
    for t in (0.5, 1, 2, 3, 5, 10, 20, 30, 60):
        n = B.repeats_for(t, cap, lo)
        k = max(k for k in KS if k <= n)  # the tabulated k at or below n: a conservative reading
        r = tab[(tab.band == band(t)) & (tab.k == k)].iloc[0]
        rows.append(dict(run_s=t, repeats=n, plan_s=round((n + 1) * t, 1), standard_plan_s=51 * t,
                         band_used=r.band, k_used=k, pair_median=r.pair_median, pair_p95=r.pair_p95,
                         se_median=r.se_median))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(B.RESULTS / "bench_v1"))
    ap.add_argument("--cap", type=float, default=120.0, help="measured seconds per plan")
    ap.add_argument("--min-repeats", type=int, default=5)
    ap.add_argument("--probes", default="")
    a = ap.parse_args(argv)
    from qctn.bench import Dataset

    tab = table(Dataset.load(a.dataset))
    tab.to_csv(B.RESULTS / "bl_protocol.csv", index=False)
    pd.set_option("display.width", 200)
    print((tab.set_index(["band", "k"]) * 1).round(4).to_string())
    r = rule(tab, a.cap, a.min_repeats)
    r.to_csv(B.RESULTS / "bl_protocol_rule.csv", index=False)
    print(r.round(4).to_string())
    if a.probes and Path(a.probes).exists():
        p = pd.read_csv(a.probes)
        p = p[p.n >= 3]
        print("probes: per-run coefficient of variation, by run time")
        print(p.assign(band=p.mean_s.map(band)).groupby("band").cv.describe().round(4).to_string())


if __name__ == "__main__":
    sys.exit(main())
