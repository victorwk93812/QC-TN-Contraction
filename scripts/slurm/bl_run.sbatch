#!/bin/bash
# Larger circuits: run one Python command of the bl_* experiments on a compute node. Submit from the repository
# root (a worktree is fine) after `mkdir -p results/raw/bl/slurm`, with the resources on the command line:
#     # CPU: the size sweep, the planning runs
#     sbatch -p nchc,normal --exclude=DGX102 -t 01:00:00 --cpus-per-task=8 scripts/slurm/bl_run.sbatch \
#         experiments/bl_sizes.py sweep
#     # GPU: the probes (one GPU, all plans of a circuit back to back)
#     sbatch -p nchc,normal --exclude=DGX102 -t 00:30:00 --gres=gpu:1 --cpus-per-task=8 \
#         scripts/slurm/bl_run.sbatch experiments/bl_probe.py run --circuits QFT_29,RQC_3_8_52
# The thread count is the job's --cpus-per-task (8 if unset). Paths come from the checkout: the venv and
# external/ of the main checkout unless QCTN_PYTHON / QCTN_EXTERNAL are set. A GPU job refuses a card that
# something else is using (as scripts/slurm/cm_run.sbatch does) and logs the node's jobs and GPUs at its start
# and end.
#SBATCH --job-name=qctn-bl
#SBATCH --output=results/raw/bl/slurm/%j.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT"
MAIN=$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")
PY=${QCTN_PYTHON:-$MAIN/.venv/bin/python}
EXT=${QCTN_EXTERNAL:-$MAIN/external}
N=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N RAYON_NUM_THREADS=1
export PYTHONPATH=$ROOT/src QCTN_EXTERNAL=$EXT
neighbours() {
    # the node's other jobs (resources only, no user names) and its GPUs
    squeue -h -w "$(hostname -s)" -o "%i %b %C %T" 2>/dev/null | sed "s/^/job /"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | sed "s/^/gpu /"
}
echo "node $(hostname -s), job ${SLURM_JOB_ID:-}, threads $N, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}, load $(cut -d' ' -f1-3 /proc/loadavg)"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
    APPS=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    if [ -z "${QCTN_ALLOW_BUSY_GPU:-}" ] && { [ -n "$APPS" ] || [ "${USED:-0}" -gt 64 ]; }; then
        echo "GPU busy before the job started (processes: ${APPS:-none listed}; memory used: ${USED} MiB): not timing here"
        exit 3
    fi
    echo "neighbours at start:"
    neighbours
fi
date +"start %F %T"
"$PY" "$@"
echo "python exit $?, load $(cut -d' ' -f1-3 /proc/loadavg)"
date +"end %F %T"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "neighbours at end:"
    neighbours
fi
