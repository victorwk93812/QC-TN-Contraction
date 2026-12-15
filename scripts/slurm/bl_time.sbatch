#!/bin/bash
# Larger circuits, stage 2: time the plans, one task per shard of results/bl_time_shards.csv
# (experiments/bl_time.py run). All plans of a circuit run in one task on one GPU. Submit from the repository
# root (a worktree is fine) after `mkdir -p results/raw/bl/slurm`, one job per shard, with the node, partition
# and time limit BEFORE the script name; the session and the shard are the script's arguments:
#     sbatch -p nchc,normal --exclude=DGX102 -w DGX103 -t 03:00:00 scripts/slurm/bl_time.sbatch s1 --shard 0
#     sbatch -p nchc,normal --exclude=DGX102 -w DGX110 -t 02:00:00 scripts/slurm/bl_time.sbatch s2 --shard 0
# Restartable: output goes to results/raw/bl/$BL_TAG (default time1); a rerun of a shard skips the circuits whose
# file is complete. Paths come from the checkout: the venv and external/ of the main checkout unless
# QCTN_PYTHON / QCTN_EXTERNAL are set. The job refuses a GPU that something else is using and logs the node's
# other jobs and GPUs at its start and end. Further arguments go to the script (e.g. --deadline 9000).
#SBATCH --job-name=qctn-bl-time
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=results/raw/bl/slurm/time-%j.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT"
MAIN=$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")
PY=${QCTN_PYTHON:-$MAIN/.venv/bin/python}
EXT=${QCTN_EXTERNAL:-$MAIN/external}
OUT=$ROOT/results/raw/bl/${BL_TAG:-time1}
SESSION=${1:?session (s1 or s2)}
shift
mkdir -p "$OUT"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=$ROOT/src QCTN_EXTERNAL=$EXT
neighbours() {
    # the node's jobs (resources only, no user names) and its GPUs
    squeue -h -w "$(hostname -s)" -o "%i %b %C %T" 2>/dev/null | sed "s/^/job /"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | sed "s/^/gpu /"
}
echo "node $(hostname -s), job ${SLURM_JOB_ID:-}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}, load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
APPS=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
if [ -z "${QCTN_ALLOW_BUSY_GPU:-}" ] && { [ -n "$APPS" ] || [ "${USED:-0}" -gt 64 ]; }; then
    echo "GPU busy before the job started (processes: ${APPS:-none listed}; memory used: ${USED} MiB): not timing here"
    exit 3
fi
echo "neighbours at start:"
neighbours
date +"start %F %T"
"$PY" experiments/bl_time.py run --session "$SESSION" --out "$OUT" --calibrate "$@"
echo "python exit $?, load $(cut -d' ' -f1-3 /proc/loadavg)"
date +"end %F %T"
echo "neighbours at end:"
neighbours
