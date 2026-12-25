"""Larger circuits, stage 2: the networks added after the reference session.

    PYTHONPATH=src .venv/bin/python experiments/bl_additions.py select [--shards 16]

Two additions, chosen by rules fixed before any of them was planned or timed (`results/bl_add_circuits.csv`,
the networks for `bl_generate.py run --circuits-file` and `bl_time.py`; column `kind`):

- `seed`: other gate draws. The reference set's RQC networks are all the catalog's default draw (seed 42), and
  the hyperindex form of a network depends on the draw. Twelve of the reference session's large-step RQC
  candidates are built again with seeds 1 and 2 (`<name>[seed=k]`, own network records). The twelve span the
  measured outcomes: by the best-of-seven saving against MinFill in the reference session (`best7`,
  Girvan-Newman limit 30 s), four with no faster plan (saving under 2.7%), four in the middle (30 to 75%), four
  with a large saving (85% and more); within each class the candidates are sorted by their MinFill time and four
  taken evenly spaced, the ends included.
- `depth`: more RQC networks from the stage 1 sweep (`results/bl_sweep.csv`, seed 42), none of them in the
  reference list, chosen from the sweep's predictions alone:
  (a) on each of the eight grids of at most 24 qubits that have several fitting depths of a second or more
      (2x9, 2x10, 2x11, 2x12, 3x6, 3x7, 4x4, 4x5), three more depths whose MinFill plan fits (13 GB with
      copies) and is predicted at 1 s or more, evenly spaced in log predicted seconds, the ends included: 24;
  (b) of the grids with no network in the reference list, the sixteen whose slowest fitting MinFill plan is
      predicted slowest, that plan's network each (0.6 to 1 s predicted): mostly wider and shallower grids.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402
import bl_sizes as S  # noqa: E402

R = B.RESULTS
SEEDS = (1, 2)
CLASSES = (("none", -1.0, 0.027), ("middle", 0.30, 0.75), ("large", 0.85, 2.0))
NARROW = ("RQC 2x9", "RQC 2x10", "RQC 2x11", "RQC 2x12", "RQC 3x6", "RQC 3x7", "RQC 4x4", "RQC 4x5")


def even(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """`k` rows of `d` (in its order), evenly spaced, the ends included."""
    if len(d) <= k:
        return d
    return d.iloc[sorted({round(i * (len(d) - 1) / (k - 1)) for i in range(k)})]


def pick_seeds(res: pd.DataFrame) -> pd.DataFrame:
    r = res[(res.strategy == "best7") & (res.gn_limit_s == 30.0) & (res.group == "candidates, large steps")
            & (res.family == "RQC")]
    out = []
    for name, lo, hi in CLASSES:
        d = r[(r.saving_share >= lo) & (r.saving_share < hi)].sort_values(["t_mf", "circuit"])
        out.append(even(d, 4).assign(outcome=name))
    return pd.concat(out)[["circuit", "outcome", "t_mf", "saving_share", "pick"]]


def pick_depths(sweep: pd.DataFrame, listed: set[str], limit_gb: float) -> pd.DataFrame:
    sw = S.distinct_networks(sweep[sweep.catalog_family & (sweep.family == "RQC")])
    sw = sw[S.classify(sw, limit_gb) == "fits"]
    out = []
    for s in NARROW:
        d = sw[(sw.series == s) & (sw.pred_a_s >= 1.0) & ~sw.circuit.isin(listed)]
        out.append(S.thin(d, 3).assign(rule="a: narrow grid, three more depths"))
    have = set(sw[sw.circuit.isin(listed)].series)
    top = sw[~sw.series.isin(have)].sort_values("pred_a_s").groupby("series").tail(1)
    out.append(top.sort_values("pred_a_s").tail(16).assign(rule="b: grid not in the list, its slowest fitting network"))
    return pd.concat(out)


def select(a) -> None:
    res = pd.read_csv(R / "bl_res_circuits.csv")
    cand = pd.read_csv(R / "bl_candidates.csv")
    sweep = pd.read_csv(R / "bl_sweep.csv")
    rows = []
    seeds = pick_seeds(res)
    for r in seeds.itertuples():
        for k in SEEDS:
            rows.append(dict(circuit=f"{r.circuit}[seed={k}]", kind="seed", base=r.circuit, seed=k,
                             rule=f"outcome with seed 42: {r.outcome}", base_saving_share=round(r.saving_share, 4),
                             base_t_mf=round(r.t_mf, 4)))
    depths = pick_depths(sweep, set(cand.circuit), a.limit_gb)
    for r in depths.itertuples():
        rows.append(dict(circuit=r.circuit, kind="depth", base=r.circuit, seed=B_SEED, rule=r.rule,
                         sweep_pred_s=round(r.pred_a_s, 4), sweep_peak_copy_gb=round(r.peak_copy_gb, 3)))
    df = pd.DataFrame(rows)
    info = []
    for name in df.circuit:  # the label and size of each network as built
        c, circ, tn, _ = B.network(name)
        info.append(dict(family=c.family, source=c.label(), qubits=circ.n_qubits, tensors=len(tn.tensors)))
    df = pd.concat([df, pd.DataFrame(info)], axis=1)
    df["aliases"] = ""
    df["sample"] = False
    df["role"] = df.kind
    df = df.sort_values("tensors", ascending=False).reset_index(drop=True)
    df["gen_shard"] = [i % a.shards for i in range(len(df))]
    df.to_csv(a.out, index=False)
    print(seeds.round(3).to_string())
    print(df.groupby(["kind", "rule"]).agg(n=("circuit", "size"), tensors_max=("tensors", "max"),
                                           pred_min=("sweep_pred_s", "min"), pred_max=("sweep_pred_s", "max")).to_string())
    print(f"{len(df)} networks -> {a.out}")


B_SEED = 42


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--out", default=str(R / "bl_add_circuits.csv"))
    p.add_argument("--limit-gb", type=float, default=B.FIT_GB)
    p.add_argument("--shards", type=int, default=16)
    a = ap.parse_args(argv)
    select(a)


if __name__ == "__main__":
    sys.exit(main())
