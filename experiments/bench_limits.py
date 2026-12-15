"""Benchmark pilot: do the three anytime solvers stop at 10 s, 1 s and 0.1 s, and do they return a plan?

    PYTHONPATH=src .venv/bin/python experiments/bench_limits.py [--circuits a,b,...] [--limits 10,1,0.1]
        [--repeats 2] [--out results/bench_limits.csv]

Run it on a compute node (`srun -c 8 ...`), not on the login node. For each circuit, solver (FlowCutter,
Tamaki, Jdrasil) and limit, the solver is started as `qctn.plans.pace.run` starts it (same command, graph on
stdin, own process group) and sent SIGTERM at the limit. Unlike `pace.run`, this watches the process instead
of reading once, and records

- `own_exit_s`: when the solver ended on its own before the limit (empty if it was stopped);
- `exit_after_term_s`: seconds from SIGTERM to the end of the process (`killed` if it needed SIGKILL after 30 s);
- `valid_at_term`, `valid_at_delay`, `valid_at_exit`: whether the output file held a complete decomposition of
  the bond graph at the SIGTERM (when QXGraphDecompositions' `flow_cutter` reads it), `pace.READ_DELAY` (1 s)
  later (when `pace.run` reads it; earlier if the process has ended), and once the process ended;
- `width_at_delay`, `width_at_exit`: the decomposition's width then;
- `returncode`, and `first_output_s`: when the output file first became non-empty (polled every 10 ms).

`generate` falls back to MinFill when `valid_at_delay` is false. The default circuits span 52 to 29499 tensors.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "QNN_3,RQC_4_12,QFT_21,RQC_7_20,QNN_17,GHZ_999,QWALK_7,GROVER_13"
SOLVERS = ("fc", "tamaki", "jdrasil")
POLL = 0.01


def probe(solver: str, gr: str, lg, limit: float, grace: float = 30.0) -> dict:
    from qctn.plans import pace
    from qctn.plans import qxtools as qx

    def state(path):
        td = qx.parse_td(Path(path).read_text())
        return (True, td.width) if qx.valid_td(td, lg) else (False, None)

    row: dict = {}
    with tempfile.TemporaryDirectory() as d:
        fin, fout = Path(d) / "graph.gr", Path(d) / "td.out"
        fin.write_text(gr)
        with open(fin) as stdin, open(fout, "w") as out:
            t0 = time.time()
            p = subprocess.Popen(pace.command(solver), stdin=stdin, stdout=out, stderr=subprocess.DEVNULL,
                                 cwd=d, start_new_session=True)
            first = None
            while time.time() - t0 < limit and p.poll() is None:
                if first is None and fout.stat().st_size > 0:
                    first = time.time() - t0
                time.sleep(POLL)
            if p.poll() is not None:  # ended on its own
                row.update(own_exit_s=round(time.time() - t0, 3), stopped=False)
                v, w = state(fout)
                row.update(valid_at_term=v, valid_at_delay=v, valid_at_exit=v, width_at_delay=w, width_at_exit=w)
            else:
                os.killpg(p.pid, signal.SIGTERM)
                t1 = time.time()
                row.update(stopped=True, valid_at_term=state(fout)[0])
                try:
                    p.wait(timeout=pace.READ_DELAY)
                except subprocess.TimeoutExpired:
                    pass
                row["valid_at_delay"], row["width_at_delay"] = state(fout)
                try:
                    p.wait(timeout=grace)
                    row["exit_after_term_s"] = round(time.time() - t1, 3)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                    row["exit_after_term_s"] = "killed"
                row["valid_at_exit"], row["width_at_exit"] = state(fout)
            if first is None and fout.stat().st_size > 0:
                first = time.time() - t0
            row.update(returncode=p.returncode, first_output_s=None if first is None else round(first, 3),
                       total_s=round(time.time() - t0, 3))
    return row


def main(argv=None):
    from qctn.bench.provenance import host_class
    from qctn.catalog import candidates
    from qctn.plans import qxtools as qx
    from qctn.tn import build

    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", default=DEFAULT)
    ap.add_argument("--limits", default="10,1,0.1")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_limits.csv"))
    a = ap.parse_args(argv)
    rows = []
    host = host_class()
    for c in a.circuits.split(","):
        tn = build(candidates(c)[0].build())
        lg = qx.line_graph(tn)
        gr = lg.to_gr()
        mf_width = qx.min_fill(lg)[0]
        for rep in range(a.repeats):
            for lim in (float(x) for x in a.limits.split(",")):
                for s in SOLVERS:
                    r = dict(circuit=c, tensors=len(tn.tensors), bonds=len(lg.bonds), solver=s, limit_s=lim,
                             repeat=rep, minfill_width=mf_width, **probe(s, gr, lg, lim), host=host)
                    rows.append(r)
                    print({k: v for k, v in r.items() if k != "host"}, flush=True)
                    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    sys.exit(main())
