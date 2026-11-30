#!/bin/bash
#SBATCH --job-name=tqfm_trace
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4096
#SBATCH --array=0-2

# Rerun one stored run (default: circles, #Layers 1, run 19) for DL, ML and LLL, one loss per array task, and record
# the loss, cross-overlap and training accuracy at every loss evaluation (trace_run.py).
# Usage: sbatch run_trace.sh [dataset depth run_id]

set -euo pipefail

DATASET=${1:-circles}
DEPTH=${2:-1}
RUN_ID=${3:-19}
LOSSES=(hilbert_schmidt pre_determine_inner log_likelihood_macro)
LOSS=${LOSSES[$SLURM_ARRAY_TASK_ID]}
echo "trace: dataset=$DATASET depth=$DEPTH run_id=$RUN_ID loss=$LOSS"

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python3.13 trace_run.py --dataset "$DATASET" --depth "$DEPTH" --run_id "$RUN_ID" --loss "$LOSS" \
    --workers "$SLURM_CPUS_PER_TASK"
