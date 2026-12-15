"""Command line: run a calibration, refit one, or show a calibration file.

    python -m qctn.cost calibrate --backend cupy --out v100.json [--measurement v100.raw.json] [--quick | --tiny]
    python -m qctn.cost fit v100.raw.json --out v100.json [--stat median]
    python -m qctn.cost show v100.json
"""
from __future__ import annotations

import argparse
import json
import sys

from qctn.cost import calibration as C
from qctn.cost.model import load

QUICK = dict(n_structure=80, n_size=100, repeats=20, step_budget=0.1, max_step=0.03)
TINY = dict(n_structure=40, n_size=40, repeats=10, device_repeats=4, step_budget=0.05, max_step=0.02)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m qctn.cost", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calibrate", help="time the synthetic grid on a backend and write a calibration file")
    p.add_argument("--backend", default="numpy", choices=("numpy", "cupy"))
    p.add_argument("--out", required=True, help="calibration file (JSON)")
    p.add_argument("--measurement", default=None, help="also keep the raw measurement here (JSON)")
    p.add_argument("--stat", default="mean", choices=C.STATS)
    p.add_argument("--quick", action="store_true", help=f"a shorter calibration: {QUICK}")
    p.add_argument("--tiny", action="store_true", help=f"the shortest one: {TINY}")
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--step-budget", type=float, default=None, help="seconds of repeats per step")
    p.add_argument("--max-step", type=float, default=None, help="skip steps whose single call is over this (s)")
    p.add_argument("--n-structure", type=int, default=None)
    p.add_argument("--n-size", type=int, default=None)
    p.add_argument("--max-log2-el", type=int, default=None)
    p.add_argument("--max-log2-flops", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("fit", help="fit a calibration from a kept measurement")
    p.add_argument("measurement")
    p.add_argument("--out", required=True)
    p.add_argument("--stat", default="mean", choices=C.STATS)
    p = sub.add_parser("show", help="print a calibration file's prices")
    p.add_argument("calibration")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        opts = dict(TINY) if a.tiny else dict(QUICK) if a.quick else {}
        for k in ("repeats", "step_budget", "max_step", "n_structure", "n_size", "max_log2_el", "max_log2_flops"):
            if getattr(a, k) is not None:
                opts[k] = getattr(a, k)
        m = C.measure(a.backend, seed=a.seed, progress=lambda s: print(s, flush=True), **opts)
        if a.measurement:
            C.save_measurement(m, a.measurement)
        model = C.fit(m, stat=a.stat)
        model.save(a.out)
        print(f"calibration took {m['seconds']} s; {json.dumps(model.meta['grid_steps'])}")
        print(json.dumps(model.meta["fit"], indent=1))
    elif a.cmd == "fit":
        model = C.fit(C.load_measurement(a.measurement), stat=a.stat)
        model.save(a.out)
        print(json.dumps(model.meta["fit"], indent=1))
    else:
        model = load(a.calibration)
        env = model.meta.get("environment", {})
        print(f"{env.get('backend')} on {env.get('device')}, {env.get('date')}, "
              f"{model.meta.get('calibration_seconds')} s")
        for k in sorted(set(model.host) | set(model.device)):
            print(f"{k:22s} host {model.host.get(k, 0.0):10.3e} s   device {model.device.get(k, 0.0):10.3e} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
