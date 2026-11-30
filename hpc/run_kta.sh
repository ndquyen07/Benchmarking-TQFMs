#!/bin/bash
#SBATCH --job-name=tqfm_kta
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4096
#SBATCH --array=0-119%10

# Kernel-target alignment loss for one dataset: runs 1-20 x #Layers 1-6 = 120 tasks, one loss on one CPU
# each, at most 10 running at once (%10). Starts from the init theta saved by the main runs.
# Usage: sbatch -J tqfm_kta_moons run_kta.sh moons      (or circles / gaussian)
# Tasks whose results already exist are skipped, so the same command can be resubmitted after failures.

set -euo pipefail

DATASET=${1:?usage: sbatch run_kta.sh moons|circles|gaussian}
N_RUNS=20
RUN_ID=$(( 1 + SLURM_ARRAY_TASK_ID % N_RUNS ))
DEPTH=$(( 1 + SLURM_ARRAY_TASK_ID / N_RUNS ))
echo "kta: dataset=$DATASET run_id=$RUN_ID depth=$DEPTH"

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # stay on the one allocated CPU

python3.13 parallel_losses_kta.py --dataset "$DATASET" --run_id "$RUN_ID" --depth "$DEPTH" --maxiter 2000
