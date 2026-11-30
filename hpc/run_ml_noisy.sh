#!/bin/bash
#SBATCH --job-name=tqfm_ml_noisy
#SBATCH --output=/data/%u/logs/%x_%A_%a.out
#SBATCH --error=/data/%u/logs/%x_%A_%a.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=16384
#SBATCH --array=0-59%10

# ML loss (pre_determine_inner) with shots and hardware noise, #Layers 4, runs 1-20, on moons, circles and gaussian:
# the noisy LLL experiment (run_tqfm_{moon,circle,gauss_3class}_loglik.sh) with only the loss changed.
# 60 tasks, at most 10 running at once (%10). Task t: dataset DATASETS[t / 20], run 1 + t % 20.
# Gaussian comes first: its runs are the longest (LLL: 9 h on average, up to 14 h; moons/circles: about 3 h).
# Tasks whose results already exist are skipped, so the same command can be resubmitted after failures.

set -euo pipefail

DATASETS=(gauss_3class circle moon)
T=$SLURM_ARRAY_TASK_ID
DATASET=${DATASETS[$(( T / 20 ))]}
RUN_ID=$(( 1 + T % 20 ))
DEPTH=4
QFM_DIR=/data/ndquyen/qfm

# Sample sizes as in the noisy LLL runs
case $DATASET in
    gauss_3class) SIZES=(--n_train 200 --n_val 100 --n_test 200) ;;
    *)            SIZES=(--n_train 100 --n_val 50 --n_test 100) ;;
esac

# ---- hardware noise model, as in the noisy LLL runs (set any value to 0 to disable that channel) ----
DEPOL_1Q=0.001      # depolarizing error prob, 1-qubit gates (ry, rz)
DEPOL_2Q=0.01       # depolarizing error prob, 2-qubit gates (cx)
READOUT=0.01        # symmetric readout error prob

RESULTS_DIR=$QFM_DIR/results_losses_${DATASET}_ml_from_Eff_noisy
DONE=$RESULTS_DIR/training_times_depth${DEPTH}_ansatzEfficientSU2_run${RUN_ID}.json
echo "ml_noisy: dataset=$DATASET run_id=$RUN_ID depth=$DEPTH results=$RESULTS_DIR"
if [ -f "$DONE" ]; then
    echo "Skipping: $DONE already exists"
    exit 0
fi

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"

python3.13 parallel_losses_${DATASET}_ml_from_Eff.py --run_id ${RUN_ID} --depth ${DEPTH} --ansatz EfficientSU2 --optimizer COBYLA --maxiter 2000 --shots 1024 "${SIZES[@]}" \
    --depol_1q ${DEPOL_1Q} --depol_2q ${DEPOL_2Q} --readout_error ${READOUT} \
    --results_dir ${RESULTS_DIR} \
    --init_theta_source_dir $QFM_DIR/results_losses_${DATASET}_Eff
