#!/bin/bash
#SBATCH --job-name=tqfm_assign
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8192
#SBATCH --array=0-39%10

# Every target assignment for ML and LLL on one dataset: runs 1-20 x #Layers 1-2 = 40 tasks, each training
# 12 (moons, circles) or 24 (gaussian) assignments x 2 losses on 4 CPUs; at most 10 tasks running at once (%10).
# Usage: sbatch -J tqfm_assign_moons run_assign.sh moons      (or circles / gaussian)
# Finished tasks are skipped and interrupted ones resume, so the same command can be resubmitted after failures.

set -euo pipefail

DATASET=${1:?usage: sbatch run_assign.sh moons|circles|gaussian}
N_RUNS=20
RUN_ID=$(( 1 + SLURM_ARRAY_TASK_ID % N_RUNS ))
DEPTH=$(( 1 + SLURM_ARRAY_TASK_ID / N_RUNS ))
echo "assign: dataset=$DATASET run_id=$RUN_ID depth=$DEPTH"

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python3.13 parallel_assign.py --dataset "$DATASET" --run_id "$RUN_ID" --depth "$DEPTH" --workers "$SLURM_CPUS_PER_TASK"
