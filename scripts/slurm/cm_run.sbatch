#!/bin/bash
# Cost model: run one Python command of the cost-model work on a compute node. Submit from the repository root
# (a worktree is fine) after `mkdir -p results/raw/cm/slurm`, with the resources on the command line:
#     # GPU: calibrate, then time a sample of circuits in the same job (experiments/cm_session.py)
#     sbatch -p nchc,normal -t 01:00:00 --gres=gpu:1 --cpus-per-task=8 scripts/slurm/cm_run.sbatch \
#         experiments/cm_session.py --backend cupy --name v100_a --quick-too --circuits GHZ_10,QFT_12
#     # CPU, whole cores, on a node where nothing else of ours runs
#     sbatch -p nchc,normal -t 01:30:00 --cpus-per-task=8 --hint=nomultithread scripts/slurm/cm_run.sbatch \
#         experiments/cm_session.py --backend numpy --name cpu8_a --quick-too --circuits GHZ_10,QFT_12
#     # a calibration alone
#     sbatch -p nchc,normal -t 00:20:00 --gres=gpu:1 --cpus-per-task=8 scripts/slurm/cm_run.sbatch \
#         -m qctn.cost calibrate --backend cupy --out results/cm_cal_v100_b.json
# The thread count is the job's --cpus-per-task (8 if unset). Paths come from the checkout: the venv and
# external/ of the main checkout unless QCTN_PYTHON / QCTN_EXTERNAL are set. Two CPU jobs on one node disturb each
# other's timings (src/notes/ext-cost-model.md), so give each its own node (-w).
#SBATCH --job-name=qctn-cm
#SBATCH --output=results/raw/cm/slurm/%j.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT"
MAIN=$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")
PY=${QCTN_PYTHON:-$MAIN/.venv/bin/python}
EXT=${QCTN_EXTERNAL:-$MAIN/external}
N=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N PYTHONPATH=$ROOT/src QCTN_EXTERNAL=$EXT
echo "node $(hostname -s), job ${SLURM_JOB_ID:-}, threads $N, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
    # Refuse a GPU that something else is using: Slurm has handed out cards with processes started outside it
    # (DGX102, GPU 0), and timings next to them are wrong. QCTN_ALLOW_BUSY_GPU=1 overrides.
    APPS=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    if [ -z "${QCTN_ALLOW_BUSY_GPU:-}" ] && { [ -n "$APPS" ] || [ "${USED:-0}" -gt 64 ]; }; then
        echo "GPU busy before the job started (processes: ${APPS:-none listed}; memory used: ${USED} MiB): not timing here"
        exit 3
    fi
fi
date +"start %F %T"
"$PY" "$@"
echo "python exit $?"
date +"end %F %T"
