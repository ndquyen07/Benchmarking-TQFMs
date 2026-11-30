#!/bin/bash
#SBATCH --job-name=tqfm_gauss_fix
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=4096
#SBATCH --array=0-59%10

# Rerun gaussian #Layers 1-3, runs 1-20 with the current code: those runs used the old DL normalization.
# Each run starts from its saved shared_init_theta. ML and LLL reproduce the stored runs only if the
# software (scipy's COBYLA) matches the original one: check with check_reproduction.py first.
# The results in results_losses_gaussian are OVERWRITTEN: back the folder up before submitting.
# Usage: sbatch run_gaussian_fix.sh

set -euo pipefail

QFM_DIR=/data/ndquyen/qfm
RUN_ID=$(( 1 + SLURM_ARRAY_TASK_ID % 20 ))
DEPTH=$(( 1 + SLURM_ARRAY_TASK_ID / 20 ))
echo "gaussian fix: run_id=$RUN_ID depth=$DEPTH"

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"

python3.13 parallel_losses_gauss_3class_from_Eff.py --run_id "$RUN_ID" --depth "$DEPTH" --ansatz EfficientSU2 --maxiter 2000 \
    --results_dir "$QFM_DIR/results_losses_gaussian" \
    --init_theta_source_dir "$QFM_DIR/results_losses_gaussian"
