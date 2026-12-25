#!/bin/bash
# Residual ranker: run one Python command of this work on a compute node. Submit from the repository root (a
# worktree is fine) after `mkdir -p results/raw/rr/slurm`, with the resources on the command line:
#     # CPU: compile every benchmark plan and list its steps (experiments/rr_table.py), 8 processes
#     sbatch -p nchc,normal -t 01:00:00 --cpus-per-task=8 scripts/slurm/rr_run.sbatch experiments/rr_table.py bench
#     # GPU: a calibration on a node of the benchmark's reference session
#     sbatch -p nchc --exclude=DGX102 -w DGX106 -t 00:15:00 --gres=gpu:1 --cpus-per-task=8 \
#         scripts/slurm/rr_run.sbatch -m qctn.cost calibrate --backend cupy --out results/cm_cal_v100_c.json
# The thread count is the job's --cpus-per-task (8 if unset; never more than 8). Paths come from the checkout:
# the venv and external/ of the main checkout unless QCTN_PYTHON / QCTN_EXTERNAL are set. A GPU job refuses a
# card that another process is using, as scripts/slurm/cm_run.sbatch does, and logs the node's GPUs at the start
# and at the end.
#SBATCH --job-name=qctn-rr
#SBATCH --output=results/raw/rr/slurm/%j.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT"
MAIN=$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")
PY=${QCTN_PYTHON:-$MAIN/.venv/bin/python}
EXT=${QCTN_EXTERNAL:-$MAIN/external}
N=${SLURM_CPUS_PER_TASK:-8}
[ "$N" -gt 8 ] && N=8
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N PYTHONPATH=$ROOT/src QCTN_EXTERNAL=$EXT
echo "node $(hostname -s), job ${SLURM_JOB_ID:-}, threads $N, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}, load $(cut -d' ' -f1-3 /proc/loadavg)"
neighbours() {
    # the node's GPUs as the driver sees them (all cards, not only ours) and the jobs Slurm has on the node
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ';'
    echo
    squeue -h -w "$(hostname -s)" -o "%i %b %T" 2>/dev/null | tr '\n' ';'
    echo
}
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
    APPS=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    if [ -z "${QCTN_ALLOW_BUSY_GPU:-}" ] && { [ -n "$APPS" ] || [ "${USED:-0}" -gt 64 ]; }; then
        echo "GPU busy before the job started (processes: ${APPS:-none listed}; memory used: ${USED} MiB): not timing here"
        exit 3
    fi
    echo "neighbours at start:"; neighbours
fi
date +"start %F %T"
"$PY" "$@"
echo "python exit $?, load $(cut -d' ' -f1-3 /proc/loadavg)"
date +"end %F %T"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then echo "neighbours at end:"; neighbours; fi
