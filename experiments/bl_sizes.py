"""Larger circuits, stage 1: which instances have a MinFill plan that takes seconds on a V100 and fits it.

    # CPU, 8 processes (scripts/slurm/bl_run.sbatch): every family, growing until nothing fits
    PYTHONPATH=src .venv/bin/python experiments/bl_sizes.py sweep [--out results/bl_sweep.csv]
    # the instances for the planning runs and the size list
    PYTHONPATH=src .venv/bin/python experiments/bl_sizes.py select

`sweep` builds each instance, makes its MinFill plan (`qctn.plans.generators.generate(tn, "mf")`), compiles it
in hyperindex form and records its size and predicted run time (`bl_core.plan_size`: flops, live tensors by the
executor's count and with CuPy's operand copies, predicted seconds with the two V100 calibrations, the share of
the prediction that lies beyond the calibration grid). Nothing is contracted.

Series, each in order of size:

- RQC: every grid `rows x cols` with 2 <= rows <= cols <= 12 and `--min-qubits` <= rows x cols <=
  `--max-qubits`, depth `--depths`;
  square grids with the final Hadamard layer, as the catalog names them;
- QFT, QFT_IQFT: n from 20 up; GHZ: n up to 20000;
- every QASM family: every file the release has (`external/authors-data/circuits`), by its catalog name.
  Files of no catalog family (`graphstate`, `qftentangled`, ...) are swept under their file name and marked.

A generated series stops after `--patience` instances in a row whose plan doesn't compile or has more than
`--stop-gb` GB of live tensors: MinFill's plans grow unevenly, so a few misses don't end a series.

`merge` joins several sweeps into one table. `select` writes `results/bl_candidates.csv`, the networks for the
planning runs, one row per distinct network of the catalog's families:

- `candidate`: the MinFill plan fits (`--limit-gb`, by the count with copies) and is predicted to take
  `--min-s` to `--max-s` seconds; at most `--per-series` per series, evenly spaced in log seconds;
- `near`: for a family without a candidate, its `--near` slowest fitting instances;
- `frontier`: instances whose MinFill plan doesn't fit, evenly spaced over the swept part of the series in
  `FRONTIER`, to see whether another generator's plan fits there.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_core as B  # noqa: E402

QASM_NAMES = (  # file prefix -> catalog name pattern
    ("qft_nativegates_ibm_qiskit_opt3_", "QFT_qasm_{}"),
    ("qnn_indep_qiskit_", "QNN_{}"),
    ("vqe_nativegates_ibm_qiskit_opt3_", "VQE_{}"),
    ("grover-v-chain_nativegates_ibm_qiskit_opt3_", "GROVER_{}"),
    ("qwalk-noancilla_nativegates_ibm_qiskit_opt3_", "QWALK_{}"),
    ("random_nativegates_ibm_qiskit_opt3_", "RANDOM_{}"),
)
CATALOG_FILE_FAMILIES = ("dj", "portfolioqaoa", "pricingcall_nativegates", "groundstate")
_MODELS = None


def qasm_series() -> list[dict]:
    """One series per file prefix of the release's QASM files: names by size."""
    from qctn.paths import authors_circuits

    groups: dict[str, list] = {}
    for f in sorted(authors_circuits().glob("*.qasm")):
        m = re.fullmatch(r"(.*?)_?(\d+)", f.stem)
        prefix, k = (m[1] + "_", int(m[2])) if m else (f.stem, 0)
        name = next((pat.format(k) for p, pat in QASM_NAMES if prefix == p), f.stem)
        if f.stem == "groundstate_large_indep_qiskit_14":
            name = "groundstate_large_indep_qiskit_14_14"
        groups.setdefault(prefix.rstrip("_"), []).append((k, name))
    out = []
    for prefix, names in groups.items():
        known = any(prefix.startswith(p.rstrip("_")) for p, _ in QASM_NAMES) or prefix.startswith(CATALOG_FILE_FAMILIES)
        out.append(dict(series=f"qasm:{prefix}", names=[n for _, n in sorted(names)], patience=None,
                        catalog_family=known))
    return out


def all_series(a) -> list[dict]:
    lo, hi, step = (int(x) for x in a.depths.split(":"))
    out = []
    for r in range(2, 13):
        for c in range(r, 13):
            if r * c > a.max_qubits or r * c < a.min_qubits:
                continue
            out.append(dict(series=f"RQC {r}x{c}", names=[f"RQC_{r}_{c}_{d}" for d in range(lo, hi + 1, step)],
                            patience=a.patience, catalog_family=True))
    out.append(dict(series="QFT", names=[f"QFT_{n}" for n in range(20, 61)], patience=a.patience,
                    catalog_family=True))
    out.append(dict(series="QFT_IQFT", names=[f"QFT_IQFT_{n}" for n in range(16, 61)], patience=a.patience,
                    catalog_family=True))
    ghz = (1000, 1500, 2000, 2500, 3000, 4000, 5000, 7500, 10000, 15000, 20000)
    out.append(dict(series="GHZ", names=[f"GHZ_{n}" for n in ghz], patience=None, catalog_family=True))
    return out + qasm_series()


def measure(name: str) -> dict:
    """One instance: build, MinFill, size. Errors are recorded, not raised."""
    from qctn.plans.generators import generate

    global _MODELS
    if _MODELS is None:
        _MODELS = B.models()
    row = dict(circuit=name)
    t0 = time.time()
    try:
        c, circ, tn, arrays = B.network(name)
        row.update(family=c.family, source=c.label(), qubits=circ.n_qubits, tensors=len(tn.tensors),
                   gates=len(circ.gates), build_s=round(time.time() - t0, 3))
        g = generate(tn, "mf")
        row.update(mf_s=round(g.elapsed, 4), width=g.width, **B.plan_size(tn, g.steps, arrays, _MODELS))
    except Exception as e:  # noqa: BLE001 - e.g. a gate the reader doesn't know
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    row["seconds"] = round(time.time() - t0, 2)
    return row


def run_series(job) -> list[dict]:
    s, stop_gb = job
    rows, miss = [], 0
    for name in s["names"]:
        r = measure(name)
        r.update(series=s["series"], catalog_family=s["catalog_family"])
        rows.append(r)
        ok = "error" not in r and r["peak_gb"] <= stop_gb
        miss = 0 if ok else miss + 1
        if s["patience"] is not None and miss >= s["patience"]:
            break
    print(f"{time.strftime('%H:%M:%S')} {s['series']}: {len(rows)} of {len(s['names'])} instances", flush=True)
    return rows


def sweep(a) -> None:
    series = all_series(a)
    if a.only:
        series = [s for s in series if re.search(a.only, s["series"])]
    print(f"{len(series)} series, {sum(len(s['names']) for s in series)} instances at most, {a.processes} processes",
          flush=True)
    series.sort(key=lambda s: -len(s["names"]))
    with Pool(a.processes) as pool:
        rows = [r for rs in pool.imap_unordered(run_series, [(s, a.stop_gb) for s in series]) for r in rs]
    df = pd.DataFrame(rows)
    bench = pd.read_csv(B.RESULTS / "bench_circuits.csv")
    df["in_bench"] = df.source.isin(set(bench.source))
    df = df.sort_values(["series", "tensors", "circuit"]).reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} instances -> {a.out}; errors: {int(df.error.notna().sum()) if 'error' in df else 0}")


def merge(a) -> None:
    """Several sweeps as one table: one row per circuit name, the first file's row where they overlap."""
    df = pd.concat([pd.read_csv(f) for f in a.files]).drop_duplicates("circuit")
    df = df.sort_values(["series", "tensors", "circuit"]).reset_index(drop=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} instances in {df.series.nunique()} series -> {a.out}")


def classify(df: pd.DataFrame, limit_gb: float) -> pd.Series:
    """`fits`, `memory`, `labels` (over 52 einsum labels) or `error` per row."""
    err = df.error.fillna("") if "error" in df else pd.Series("", index=df.index)
    out = pd.Series("fits", index=df.index)
    out[df.peak_copy_gb > limit_gb] = "memory"
    out[err.str.contains("labels")] = "labels"
    out[(err != "") & ~err.str.contains("labels")] = "error"
    return out


def thin(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """At most `k` rows of `d`, evenly spaced in log predicted seconds, the ends included."""
    d = d.sort_values("pred_a_s")
    if len(d) <= k:
        return d
    x = d.pred_a_s.map(math.log).to_numpy()
    want = [x[0] + i * (x[-1] - x[0]) / (k - 1) for i in range(k)]
    idx = sorted({int(abs(x - w).argmin()) for w in want})
    return d.iloc[idx]


def distinct_networks(df: pd.DataFrame) -> pd.DataFrame:
    """One row per network. In a generated series two names can give the same circuit (an RQC depth whose layer
    has no gate on that grid adds nothing): the same series, gate count and tensor count. The smaller
    parameter is kept."""
    size = df.circuit.str.extract(r"(\d+)$")[0].astype(float)
    df = df.assign(_size=size).sort_values(["series", "_size", "circuit"])
    gen = ~df.series.str.startswith("qasm:")
    keep = ~(gen & df.duplicated(["series", "gates", "tensors"]) & df.gates.notna())
    return df[keep].drop(columns="_size")


# Series whose instances beyond MinFill's limit get the seven generators too (role `frontier`), with how many:
# is there a plan that fits where MinFill's doesn't?
FRONTIER = {"QFT": 6, "QFT_IQFT": 6, "qasm:qft_nativegates_ibm_qiskit_opt3": 6, "RQC 3x7": 2, "RQC 3x8": 2,
            "RQC 3x9": 2, "RQC 4x5": 2, "RQC 4x6": 2, "RQC 4x7": 2, "RQC 5x5": 2, "RQC 6x6": 2, "RQC 7x7": 2,
            "RQC 2x11": 2, "RQC 5x10": 2, "RQC 10x10": 2}


def spaced(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """`k` rows of `d` (in its order), evenly spaced, without the first: the positions i * n / k, i = 1..k."""
    if len(d) <= k:
        return d
    return d.iloc[sorted({min(len(d) - 1, round(i * len(d) / k) - 1) for i in range(1, k + 1)})]


def select(a) -> None:
    df = distinct_networks(pd.read_csv(a.sweep))
    df["fit"] = classify(df, a.limit_gb)
    df = df[df.tensors.fillna(0) <= a.max_tensors]
    cat = df[df.catalog_family]
    ok = cat[(cat.fit == "fits") & cat.pred_a_s.between(a.min_s, a.max_s)]
    picked = pd.concat([thin(d, a.per_series) for _, d in ok.groupby("series")]) if len(ok) else ok
    picked = picked.assign(role="candidate")
    # families without a candidate: their slowest fitting instances, for the record
    near = []
    for fam, d in cat[cat.fit == "fits"].groupby("family"):
        if fam not in set(picked.family):
            near.append(d.sort_values("pred_a_s").tail(a.near).assign(role="near"))
    # beyond MinFill's limit: instances whose MinFill plan doesn't fit
    frontier = []
    for s, k in FRONTIER.items():
        d = cat[(cat.series == s) & cat.fit.isin(["memory", "labels"])]
        d = d.assign(_size=d.circuit.str.extract(r"(\d+)$")[0].astype(float)).sort_values("_size")
        frontier.append(spaced(d, k).drop(columns="_size").assign(role="frontier"))
    out = pd.concat([picked, *near, *frontier]).drop_duplicates("circuit")
    out = out.sort_values(["family", "role", "pred_a_s"])
    cols = ["circuit", "family", "series", "role", "fit", "source", "qubits", "tensors", "ops", "log2_flops",
            "peak_gb", "peak_copy_gb", "pred_a_s", "pred_b_s", "beyond_grid_share", "top_terms", "mf_s", "in_bench"]
    out[cols].to_csv(a.out, index=False)
    print(out.groupby(["family", "role"]).agg(n=("circuit", "size"), s_min=("pred_a_s", "min"),
                                               s_max=("pred_a_s", "max"), tensors_max=("tensors", "max"))
          .round(2).to_string())
    print(f"{len(out)} instances -> {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sweep")
    p.add_argument("--out", default=str(B.RESULTS / "bl_sweep.csv"))
    p.add_argument("--processes", type=int, default=min(8, len(os.sched_getaffinity(0))))
    p.add_argument("--depths", default="16:200:1", help="RQC depths, lo:hi:step")
    p.add_argument("--min-qubits", type=int, default=16)
    p.add_argument("--max-qubits", type=int, default=64)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--stop-gb", type=float, default=64.0)
    p.add_argument("--only", default="", help="regular expression on the series name")
    p = sub.add_parser("merge")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default=str(B.RESULTS / "bl_sweep.csv"))
    p = sub.add_parser("select")
    p.add_argument("--sweep", default=str(B.RESULTS / "bl_sweep.csv"))
    p.add_argument("--out", default=str(B.RESULTS / "bl_candidates.csv"))
    p.add_argument("--limit-gb", type=float, default=B.FIT_GB)
    p.add_argument("--min-s", type=float, default=1.0)
    p.add_argument("--max-s", type=float, default=60.0)
    p.add_argument("--per-series", type=int, default=4)
    p.add_argument("--near", type=int, default=2, help="instances of a family that has no candidate")
    p.add_argument("--max-tensors", type=int, default=40000, help="larger networks are left out")
    a = ap.parse_args(argv)
    {"sweep": sweep, "merge": merge, "select": select}[a.cmd](a)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"  # one thread per process: the processes are the parallelism
    sys.exit(main())
