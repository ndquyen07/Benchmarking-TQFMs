#!/bin/bash
#SBATCH --job-name=tqfm_real
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8192
#SBATCH --array=0-119%10

# Real data for one dataset (breast_cancer: 4 qubits, fashion_mnist: 6 qubits): runs 1-20 x #Layers 1-6 = 120 tasks,
# the four losses of a task trained in parallel on 4 CPUs, at most 10 tasks running at once (%10).
# Usage: sbatch -J tqfm_breast_cancer run_real.sh breast_cancer      (or fashion_mnist)
# Tasks whose results already exist are skipped, so the same command can be resubmitted after failures.

set -euo pipefail

DATASET=${1:?usage: sbatch run_real.sh breast_cancer|fashion_mnist}
N_RUNS=20
RUN_ID=$(( 1 + SLURM_ARRAY_TASK_ID % N_RUNS ))
DEPTH=$(( 1 + SLURM_ARRAY_TASK_ID / N_RUNS ))
echo "real: dataset=$DATASET run_id=$RUN_ID depth=$DEPTH"

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # one CPU per loss

python3.13 parallel_losses_real.py --dataset "$DATASET" --run_id "$RUN_ID" --depth "$DEPTH" --maxiter 2000
