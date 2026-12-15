#!/bin/bash
# Benchmark, step 1: the seven generators with measured planning times, one array task per shard of
# results/bench_circuits.csv (experiments/bench_generate.py run). CPU only, 8 CPUs per task; the generators
# of a task run one after another. Submit from the repository root (a worktree is fine) after
# `mkdir -p results/raw/bench/logs`, with the array range, throttle, partition and time limit on the command line:
#     sbatch --array=0-19%20 -p nchc,normal -t 01:00:00 scripts/slurm/bench_generate.sbatch
# Restartable: output goes to results/raw/bench/$BENCH_TAG (default gen1); a rerun of a shard skips the circuits
# whose file is complete. Paths come from the checkout: the venv and external/ of the main checkout unless
# QCTN_PYTHON / QCTN_EXTERNAL are set. Extra arguments go to the script (e.g. --circuits QNN_3,RQC_4_12).
#SBATCH --job-name=qctn-bench-gen
#SBATCH --cpus-per-task=8
#SBATCH --output=results/raw/bench/logs/gen-%A_%a.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT"
MAIN=$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")
PY=${QCTN_PYTHON:-$MAIN/.venv/bin/python}
EXT=${QCTN_EXTERNAL:-$MAIN/external}
OUT=$ROOT/results/raw/bench/${BENCH_TAG:-gen1}
mkdir -p "$OUT"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=1
export PYTHONPATH=$ROOT/src QCTN_EXTERNAL=$EXT
echo "node $(hostname -s), job ${SLURM_JOB_ID:-} (array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}), load $(cut -d' ' -f1-3 /proc/loadavg)"
"$PY" experiments/bench_generate.py run --out "$OUT" "$@"
echo "python exit $?, load $(cut -d' ' -f1-3 /proc/loadavg)"
