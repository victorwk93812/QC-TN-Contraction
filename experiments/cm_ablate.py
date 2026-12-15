"""Cost model: what each part of the model buys, on the V100 sets (see `cm_eval.py` for the sets).

    PYTHONPATH=src .venv/bin/python experiments/cm_ablate.py

Variants of calibration `v100_a`: `full`; `no_after_blas` (without the order-dependent host term);
`no_wide` (without the price of CuPy's slow element-wise kernels); `no_device` (host times only: the sum of
per-step overheads). Writes `results/cm_ablation.csv`: accuracy and within-circuit ranking per set, variant and
mode.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


def main():
    import cm_eval as E
    from qctn.cost import load
    from qctn.cost.model import CostModel

    base = load(E.RES / "cm_cal_v100_a.json")
    variants = {
        "full": base,
        "no_after_blas": CostModel("cupy", {k: v for k, v in base.host.items() if "after_blas" not in k}, base.device),
        "no_wide": CostModel("cupy", base.host, {k: v for k, v in base.device.items() if "wide" not in k}),
        "no_device": CostModel("cupy", base.host, {}),
    }
    sets = {"v100_full": (E.measured_full(), E.load_plans(E.RAW / "plans")),
            "v100_same": (E.measured_session("v100_a"), E.load_plans(E.RAW / "plans_seeded"))}
    rows = []
    for sname, (meas, src) in sets.items():
        for vname, model in variants.items():
            df, _ = E.build_set(sname, meas, src, model)
            rk = E.ranking(df, ["cm"])
            rk = rk[rk.plans >= 3]
            for mode, g in df.groupby("mode"):
                rel = g.cm / g["mean"] - 1
                r = rk[rk["mode"] == mode]
                rows.append(dict(set=sname, variant=vname, mode=mode, plans=len(g), median_abs_rel=rel.abs().median(),
                                 bias_median=rel.median(), p90_abs_rel=rel.abs().quantile(0.9), circuits=len(r),
                                 spearman_median=r.spearman.median(), spearman_mean=r.spearman.mean(),
                                 same_best=r.same_best.mean(), regret_rel_mean=r.regret_rel.mean()))
    out = pd.DataFrame(rows)
    out.to_csv(E.RES / "cm_ablation.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
