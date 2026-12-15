"""Cost model: one session on one node: calibrate the backend, then time plans, back to back.

    PYTHONPATH=src .venv/bin/python experiments/cm_session.py --backend cupy --name v100_a \
        --circuits GHZ_10,QFT_12 [--quick-too] [--profile GHZ_10] [-- <cm_time.py run options>]

Host speed differs between nodes and between sessions on one node by several percent (and the full run's four
nodes by up to 28%, see `src/notes/ext-cost-model.md`), so a calibration is compared with plan timings taken
right after it, on the same node and cores. In order:

1. `python -m qctn.cost calibrate` -> `results/raw/cm/cal/<name>.raw.json` (the measurement) and
   `results/cm_cal_<name>.json` (the calibration);
2. with `--quick-too`, the same with `--quick` and with `--tiny` -> `..._quick`, `..._tiny`;
3. `cm_time.py run` on `--circuits` -> `results/raw/cm/time/<name>/`;
4. with `--profile`, `cm_steps.py profile` on those circuits -> `results/raw/cm/steps/<name>/`.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--circuits", default="")
    ap.add_argument("--quick-too", action="store_true")
    ap.add_argument("--profile", default="")
    ap.add_argument("--calibrate-args", default="", help="extra options for the calibration, space separated")
    a = ap.parse_args(argv)
    import cm_steps
    import cm_time
    import p4full_timing
    from qctn.cost.__main__ import main as cost

    def neighbours(phase):
        """Log the jobs on this node: another job's load changes the host's speed (see the notes)."""
        node = os.environ.get("SLURMD_NODENAME")
        if node:
            jobs = p4full_timing.sh(["squeue", "-h", "-w", node, "-o", "%i %C %b %T"]).splitlines()
            print(f"{time.strftime('%H:%M:%S')} {phase}: jobs on {node}: {jobs}", flush=True)

    raw = ROOT / "results" / "raw" / "cm"
    cal = ["calibrate", "--backend", a.backend] + a.calibrate_args.split()
    neighbours("start")
    cost(cal + ["--out", str(ROOT / "results" / f"cm_cal_{a.name}.json"),
                "--measurement", str(raw / "cal" / f"{a.name}.raw.json")])
    neighbours("calibrated")
    if a.quick_too:
        for short in ("quick", "tiny"):
            cost(cal + [f"--{short}", "--out", str(ROOT / "results" / f"cm_cal_{a.name}_{short}.json"),
                        "--measurement", str(raw / "cal" / f"{a.name}_{short}.raw.json")])
    if a.circuits:
        cm_time.main(["run", "--backend", a.backend, "--circuits", a.circuits,
                      "--out", str(raw / "time" / a.name)] + extra)
        neighbours("timed")
    if a.profile:
        cm_steps.main(["profile", "--backend", a.backend, "--circuits", a.profile,
                       "--out", str(raw / "steps" / a.name)])
    neighbours("end")


if __name__ == "__main__":
    sys.exit(main())
