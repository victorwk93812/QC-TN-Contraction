#!/bin/bash
# Benchmark, step 2: time our generators' plans, one array task per shard of results/bench_shards.csv
# (experiments/bench_time.py run). All plans of a circuit run in one task on one GPU. Submit from the repository
# root (a worktree is fine) after `mkdir -p results/raw/bench/logs`, with the session, array range, throttle,
# partition and time limit on the command line; the session is the first argument:
#     sbatch --array=0-11%4 -p nchc -t 02:00:00 scripts/slurm/bench_time.sbatch s1
#     sbatch --array=0-2 -p normal -t 01:00:00 scripts/slurm/bench_time.sbatch s2      # another node
# Restartable: output goes to results/raw/bench/$BENCH_TAG (default time1); a rerun of a shard skips the circuits
# whose file is complete. Paths come from the checkout: the venv and external/ of the main checkout unless
# QCTN_PYTHON / QCTN_EXTERNAL are set. Further arguments go to the script (e.g. --circuits QNN_3 --deadline 3000).
#SBATCH --job-name=qctn-bench-time
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=results/raw/bench/logs/time-%A_%a.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT"
MAIN=$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")
PY=${QCTN_PYTHON:-$MAIN/.venv/bin/python}
EXT=${QCTN_EXTERNAL:-$MAIN/external}
OUT=$ROOT/results/raw/bench/${BENCH_TAG:-time1}
SESSION=${1:?session (s1 or s2)}
shift
mkdir -p "$OUT"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=$ROOT/src QCTN_EXTERNAL=$EXT
echo "node $(hostname -s), job ${SLURM_JOB_ID:-} (array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
"$PY" experiments/bench_time.py run --session "$SESSION" --out "$OUT" "$@"
echo "python exit $?"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
