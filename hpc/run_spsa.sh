#!/bin/bash
#SBATCH --job-name=tqfm_spsa
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=4096
#SBATCH --array=0-59%10

# SPSA optimizer ablation for one dataset: runs 1-20 x #Layers 1-3 = 60 tasks, the three losses of a run
# trained in parallel on 3 CPUs, at most 10 tasks running at once (%10). Calibrated SPSA, 2000 loss evaluations.
# Usage: sbatch -J tqfm_spsa_moons run_spsa.sh moons [extra args for parallel_losses_spsa.py]
#   e.g. fixed steps: sbatch -J tqfm_spsa_fixed_moons run_spsa.sh moons --learning_rate 0.05 --perturbation 0.01
# Tasks whose results already exist are skipped, so the same command can be resubmitted after failures.

set -euo pipefail

DATASET=${1:?usage: sbatch run_spsa.sh moons|circles|gaussian [extra args]}
shift
N_RUNS=20
RUN_ID=$(( 1 + SLURM_ARRAY_TASK_ID % N_RUNS ))
DEPTH=$(( 1 + SLURM_ARRAY_TASK_ID / N_RUNS ))
echo "spsa: dataset=$DATASET run_id=$RUN_ID depth=$DEPTH extra=[$*]"

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"

python3.13 parallel_losses_spsa.py --dataset "$DATASET" --run_id "$RUN_ID" --depth "$DEPTH" "$@"
