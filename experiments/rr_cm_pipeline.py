"""Cost model: the pipeline recursion against the plain sum over steps, from the per-step profile.

    PYTHONPATH=src .venv/bin/python experiments/rr_cm_pipeline.py [--profile results/raw/cm/steps/explore1]

Reads the per-step profile written by `experiments/cm_steps.py profile` (job 256726, in the main checkout's
`results/raw/cm/steps/explore1` unless `--profile` is given): per plan and mode, 10 end-to-end runs (`times`)
and 3 passes with a device synchronisation after every step, giving per step the seconds until the call
returned (`host`) and until the device was idle (`total`).

Per plan, with the per-step numbers taken as the median of the passes (`min` and `mean` are also written):

- pipeline: F_k = max(F_{k-1}, H_k) + w_k with h = host and w = total - host, the recursion of
  `qctn.cost.model.pipeline` applied to measured step times;
- plain sum: the sum of the synchronised step times, sum(total);
- host sum: sum(host), what the plan would take if the device never held the host up;

each divided by the measured end-to-end time (the mean of the 10 runs). Two more columns use the calibrated
model instead of the measured steps (`results/cm_cal_v100_a.json`, another node than the profile's, so their
level carries the node's speed; their ratio doesn't): the model's prediction and the model's plain sum.

Writes `results/cm_pipeline.csv`: one row per mode and per-step statistic.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
STATS = ("median", "min", "mean")


def default_profile() -> Path:
    from qctn.paths import external_dir

    return external_dir().parent / "results" / "raw" / "cm" / "steps" / "explore1"


def plan_rows(folder: Path, model=None) -> pd.DataFrame:
    """One row per profiled plan, mode and per-step statistic."""
    from qctn.cost import pipeline

    rows = []
    for p in sorted(folder.glob("*.pkl")):
        with open(p, "rb") as f:
            plans = pickle.load(f)
        for r in plans:
            if "host" not in r or r.get("status") != "ok":
                continue
            e2e = float(np.mean(r["times"]))
            pred = model.predict_steps(r["steps"]) if model is not None else None
            for stat in STATS:
                h, t = getattr(np, stat)(r["host"], axis=0), getattr(np, stat)(r["total"], axis=0)
                rows.append(dict(plan=r["plan"], circuit=r["circuit"], mode=r["mode"], statistic=stat, steps=len(h),
                                 e2e_s=e2e, pipeline=float(pipeline(h, np.maximum(t - h, 0.0))[-1]) / e2e,
                                 plain_sum=float(t.sum()) / e2e, host_sum=float(h.sum()) / e2e,
                                 model=pred.seconds / e2e if pred else np.nan,
                                 model_sum=pred.additive / e2e if pred else np.nan))
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (mode, stat), g in df.groupby(["mode", "statistic"], sort=False):
        row = dict(mode=mode, step_statistic=stat, plans=len(g), circuits=g.circuit.nunique())
        for col in ("pipeline", "plain_sum", "host_sum"):
            x = g[col]
            row.update({f"{col}_over_measured_median": x.median(), f"{col}_over_measured_p10": x.quantile(0.1),
                        f"{col}_over_measured_p90": x.quantile(0.9), f"{col}_over_measured_min": x.min(),
                        f"{col}_over_measured_max": x.max()})
        row.update(plain_sum_over_pipeline_median=(g.plain_sum / g.pipeline).median(),
                   model_over_measured_median=g.model.median(), model_sum_over_measured_median=g.model_sum.median(),
                   model_sum_over_model_median=(g.model_sum / g.model).median())
        out.append(row)
    s = pd.DataFrame(out)
    return s.sort_values(["step_statistic", "mode"], key=lambda c: c.map({"median": 0, "min": 1, "mean": 2, "hyper": 0,
                                                                         "dense": 1})).reset_index(drop=True)


def main(argv=None):
    from qctn import cost

    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="")
    ap.add_argument("--calibration", default=str(RES / "cm_cal_v100_a.json"))
    a = ap.parse_args(argv)
    folder = Path(a.profile) if a.profile else default_profile()
    df = plan_rows(folder, cost.load(a.calibration))
    s = summary(df)
    s.to_csv(RES / "cm_pipeline.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(s.T.to_string())


if __name__ == "__main__":
    sys.exit(main())
