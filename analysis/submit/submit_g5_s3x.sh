#!/bin/bash
# G5 stage 3 extension: rows C12, C2, C4, C6 with propagation on gplus beta 0.5, pair seeds 0-2 (CPU).
set -euo pipefail
cd /home/mmyatmau/Graph-De-Anonymization
unset SLURM_JOB_ID SLURM_SUBMIT_DIR SLURM_ARRAY_TASK_ID
L=/data/mmyatmau/Graph-De-Anonymization/logs; J=scripts/moes-cluster-scripts/35_g5_ablation_job.sh
T=$(date -u +%Y%m%dT%H%M%SZ)
GB="--dataset gplus --betas 0.5 --pair-seeds 0 1 2 --pair-root runs/pilot_gplus --status exploratory"
sb() { echo "+ sbatch $*" >&2; sbatch --parsable "$@"; }
X1=$(sb -J g5_s3x_a --array=0-2 --cpus-per-task=2 --mem=64G --time=48:00:00 -o $L/g5_s3x_a_${T}_%A_%a.out -e $L/g5_s3x_a_${T}_%A_%a.out $J --side C --stage 3 --rows C12 C2 $GB)
X2=$(sb -J g5_s3x_b --array=0-2 --cpus-per-task=2 --mem=64G --time=48:00:00 -o $L/g5_s3x_b_${T}_%A_%a.out -e $L/g5_s3x_b_${T}_%A_%a.out $J --side C --stage 3 --rows C4 C6 $GB)
echo "stamp=$T code=$(git rev-parse --short HEAD) rows_C12_C2=$X1 rows_C4_C6=$X2"
