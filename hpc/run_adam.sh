#!/bin/bash
#SBATCH --job-name=tqfm_adam
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4096
#SBATCH --array=0-199%10

# Adam + parameter-shift gradients, ML and LLL (in parallel on 2 CPUs), for 5 datasets x runs 1-20 x #Layers 1-2
# = 200 tasks, at most 10 running at once (%10). Task t: dataset DATASETS[t / 40], run 1 + t % 20, depth 1 + (t % 40) / 20.
# Usage: sbatch run_adam.sh [extra args for parallel_adam.py; defaults --lr 0.01 --steps 1000]
# Tasks whose results already exist are skipped, so the same command can be resubmitted after failures.

set -euo pipefail

DATASETS=(moons circles gaussian breast_cancer fashion_mnist)
T=$SLURM_ARRAY_TASK_ID
DATASET=${DATASETS[$(( T / 40 ))]}
RUN_ID=$(( 1 + T % 20 ))
DEPTH=$(( 1 + (T % 40) / 20 ))
echo "adam: dataset=$DATASET run_id=$RUN_ID depth=$DEPTH extra=[$*]"

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # one CPU per loss

python3.13 parallel_adam.py --dataset "$DATASET" --run_id "$RUN_ID" --depth "$DEPTH" "$@"
