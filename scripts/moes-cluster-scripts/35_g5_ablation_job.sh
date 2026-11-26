#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# G5 component ablations (overleaf_writeups/exp_G5.tex) — one array task per
# pair: scripts/g5_ablation_driver.py --task-id N loads the pair once and writes
# one record per row (kinds ours_composite_centrality_ablation and
# adv_gd_w_control_ablation). With G5_PY=scripts/composite_check.py the same
# task runs the K15 check instead (--g5-default; --task-id N = case N).
#
# The #SBATCH lines below are the CPU variant (side C, as 31_baselines_job.sh:
# 2 CPUs, the thread count the existing C records ran with). For side B
# (w_control, GPU) override on the sbatch line:
#   --gres=gpu:1 --constraint=RTX6000ADA --cpus-per-task=4 --mem=32G
# and pass --device cuda to the driver: it then exits 7, with no record, on a
# node where torch sees no CUDA. The container gets --nv whenever SLURM
# allocated a GPU (or GDA_NV=1 is set). gplus: --time=48:00:00 --mem=64G.
#
# Do not call directly; submit with sbatch from the repo root, e.g.
#   sbatch --array=0-14 -o LOG -e LOG scripts/moes-cluster-scripts/35_g5_ablation_job.sh \
#       --side C --stage 1 --betas 0.1 0.2 0.3 0.4 0.5 --pair-seeds 0 1 2 \
#       --pair-root runs/sweep_nominal --status exploratory
# To run one task by hand on an interactive node:
#   bash scripts/moes-cluster-scripts/35_g5_ablation_job.sh 0 --side C --stage 1
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH -p pleiades
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH -J gda_g5

set -euo pipefail
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    source "$SLURM_SUBMIT_DIR/scripts/moes-cluster-scripts/common.sh"
else
    source "$(dirname "${BASH_SOURCE[0]:-$0}")/common.sh"
fi

TASK_ID="${SLURM_ARRAY_TASK_ID:-${1:?Usage: 35_g5_ablation_job.sh [TASK_ID] <g5_ablation_driver.py flags...> (or run as a SLURM array task)}}"
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] || shift

G5_PY="${G5_PY:-scripts/g5_ablation_driver.py}"
case "$G5_PY" in
    scripts/g5_ablation_driver.py|scripts/composite_check.py) ;;
    *) echo "ERROR: G5_PY must be scripts/g5_ablation_driver.py or scripts/composite_check.py" >&2; exit 1 ;;
esac
if [ -n "${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-}${CUDA_VISIBLE_DEVICES:-}" ]; then
    export GDA_NV=1
fi

banner "G5 ablation — task $TASK_ID ($G5_PY)"
echo " Args: $*"
echo " GPU : $([ -n "${GDA_NV:-}" ] && echo "container --nv, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" || echo none)"
echo "-------------------------------------------"

export PYTHONHASHSEED=0
in_container "$REPO/$G5_PY" --task-id "$TASK_ID" "$@"

echo "==========================================="
echo " Task $TASK_ID done: $(date)"
echo "==========================================="
