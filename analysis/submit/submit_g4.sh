#!/bin/bash
# G4 submission, stage P, stage C and stage 1 (beta 0.6). Stages 2 and 3 follow the stop rule and are submitted later.
set -euo pipefail
cd /home/mmyatmau/Graph-De-Anonymization
unset SLURM_JOB_ID SLURM_SUBMIT_DIR
S=$PWD/scripts/moes-cluster-scripts; L=/data/mmyatmau/Graph-De-Anonymization/logs
T=$(date -u +%Y%m%dT%H%M%SZ)
GR="--beta-mode nominal --out runs/pilot_gplus --dataset gplus"
BIG="--time=48:00:00 --mem=64G"; GPU="--constraint=RTX6000ADA"
sb() { echo "+ sbatch $*" >&2; sbatch --parsable "$@"; }
GEN=$(sb -o $L/g4_gen_$T.out -e $L/g4_gen_$T.out --time=06:00:00 --mem=64G $S/00_generate_adv_gd_pairs_job.sh --betas 0.6 0.7 0.8 --pair-seeds 0 1 2 $GR)
C=$(sb -J gda_bl_cc --array=0-8%9 --dependency=afterok:$GEN $BIG -o $L/g4_composite_${T}_%A_%a.out -e $L/g4_composite_${T}_%A_%a.out $S/31_baselines_job.sh --betas 0.6 0.7 0.8 --pair-seeds 0 1 2 $GR --method composite_centrality --status exploratory --note "G4 gplus: pipeline C, composite centrality and propagation, beta 0.6 to 0.8")
A=$(sb -J gda_adv --array=0-2%3 --dependency=afterok:$GEN $BIG $GPU -o $L/g4_adv_gd_b60_${T}_%A_%a.out -e $L/g4_adv_gd_b60_${T}_%A_%a.out $S/30_adv_gd_job.sh --betas 0.6 --pair-seeds 0 1 2 $GR --align-seeds 0 --status exploratory --note "G4 gplus stage 1: pipeline A, full Adv-GD, beta 0.6")
B=$(sb -J gda_wc --array=0-2%3 --dependency=afterany:$A $BIG $GPU -o $L/g4_w_control_b60_${T}_%A_%a.out -e $L/g4_w_control_b60_${T}_%A_%a.out $S/33_adv_gd_w_control_job.sh --arms B --betas 0.6 --pair-seeds 0 1 2 --pair-root runs/pilot_gplus --dataset gplus --status exploratory --allow-incomplete-records --device cuda --note "G4 gplus stage 1: pipeline B (Procrustes on composite anchors, Adv-GD refinement), beta 0.6; one align seed exists, hash rule not applied")
echo "stamp=$T gen=$GEN C=$C A=$A B=$B"
