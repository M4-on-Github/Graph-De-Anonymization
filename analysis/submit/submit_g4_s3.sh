#!/bin/bash
# G4 stage 3: A then B at beta 0.8 (stop rule: at beta 0.7 A ignited on 2 of 3 pairs, B on 3 of 3).
set -euo pipefail
cd /home/mmyatmau/Graph-De-Anonymization
unset SLURM_JOB_ID SLURM_SUBMIT_DIR SLURM_ARRAY_TASK_ID
S=$PWD/scripts/moes-cluster-scripts; L=/data/mmyatmau/Graph-De-Anonymization/logs
T=$(date -u +%Y%m%dT%H%M%SZ)
GR="--beta-mode nominal --out runs/pilot_gplus --dataset gplus"
BIG="--time=48:00:00 --mem=64G"; GPU="--constraint=RTX6000ADA"
sb() { echo "+ sbatch $*" >&2; sbatch --parsable "$@"; }
A=$(sb -J gda_adv --array=0-2%3 $BIG $GPU -o $L/g4_adv_gd_b80_${T}_%A_%a.out -e $L/g4_adv_gd_b80_${T}_%A_%a.out $S/30_adv_gd_job.sh --betas 0.8 --pair-seeds 0 1 2 $GR --align-seeds 0 --status exploratory --note "G4 gplus stage 3: pipeline A, full Adv-GD, beta 0.8")
B=$(sb -J gda_wc --array=0-2%3 --dependency=afterany:$A $BIG $GPU -o $L/g4_w_control_b80_${T}_%A_%a.out -e $L/g4_w_control_b80_${T}_%A_%a.out $S/33_adv_gd_w_control_job.sh --arms B --betas 0.8 --pair-seeds 0 1 2 --pair-root runs/pilot_gplus --dataset gplus --status exploratory --allow-incomplete-records --device cuda --note "G4 gplus stage 3: pipeline B (Procrustes on composite anchors, Adv-GD refinement), beta 0.8; one align seed exists, hash rule not applied")
echo "stamp=$T code=$(git rev-parse --short HEAD) A=$A B=$B"
