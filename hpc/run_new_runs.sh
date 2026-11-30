#!/bin/bash
#SBATCH --job-name=tqfm_new
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=4096
#SBATCH --array=0-179%10

# Extra runs 21-50 for one dataset: #Layers 1-6, all three losses (DL, ML, LLL) per job.
# One array task = one (run, #Layers); 30 runs x 6 depths = 180 tasks, at most 10 running at once (%10).
# Usage: sbatch -J tqfm_moons run_new_runs.sh moons      (or circles / gaussian)
# Tasks whose results already exist are skipped, so the same command can be resubmitted after failures.

set -euo pipefail

DATASET=${1:?usage: sbatch run_new_runs.sh moons|circles|gaussian}
QFM_DIR=/data/ndquyen/qfm
FIRST_RUN=21
N_RUNS=30
DEPTHS=(1 2 3 4 5 6)

case "$DATASET" in
    moons)    SCRIPT=parallel_losses_moon.py ;;
    circles)  SCRIPT=parallel_losses_circle.py ;;
    gaussian) SCRIPT=parallel_losses_gauss_3class.py ;;
    *) echo "unknown dataset: $DATASET" >&2; exit 1 ;;
esac

RUN_ID=$(( FIRST_RUN + SLURM_ARRAY_TASK_ID % N_RUNS ))
DEPTH=${DEPTHS[$(( SLURM_ARRAY_TASK_ID / N_RUNS ))]}
echo "dataset=$DATASET run_id=$RUN_ID depth=$DEPTH"

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"

python3.13 "$SCRIPT" --run_id "$RUN_ID" --depth "$DEPTH" --ansatz EfficientSU2 --maxiter 2000 \
    --results_dir "$QFM_DIR/results_losses_$DATASET"
