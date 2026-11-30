#!/bin/bash
# Noisy ML experiment (ML loss, shots + hardware noise, #Layers 4, runs 1-20 on gaussian, circles, moons) on a machine
# without a scheduler: the 60 tasks of run_ml_noisy.sh, at most MAX_PARALLEL at once, one thread each.
#
# Layout (everything below the folder of this script):
#   parallel_training.py, parallel_losses_*_ml_from_Eff.py, fixed_targets.py, noisy_lll_targets.json, src/
#   init/results_losses_<dataset>_Eff/shared_init_theta_depth4_ansatzEfficientSU2_run<r>.npy
#   results_losses_<dataset>_ml_from_Eff_noisy/   (output)    logs/   (one log per task + runner.log)
#
# Usage: screen -dmS ml_noisy bash run_ml_noisy_local.sh      (survives logout; screen -r ml_noisy to look)
# Tasks whose results already exist are skipped, so the same command resumes after an interruption.

set -uo pipefail

MAX_PARALLEL=${MAX_PARALLEL:-10}
PYTHON=${PYTHON:-$HOME/miniconda3/envs/svqsvm/bin/python}
DEPTH=4
DEPOL_1Q=0.001      # depolarizing error prob, 1-qubit gates (ry, rz)    } as in the noisy LLL runs
DEPOL_2Q=0.01       # depolarizing error prob, 2-qubit gates (cx)        } (checked against the noise model
READOUT=0.01        # symmetric readout error prob                       }  stored in their .pkl files)

cd "$(dirname "$0")"
ROOT=$(pwd)
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1  # Aer and numpy: one thread
export PYTHONPATH=$ROOT

run_task() {
    local dataset=$1 run_id=$2 sizes
    local results=$ROOT/results_losses_${dataset}_ml_from_Eff_noisy
    if [ -f "$results/training_times_depth${DEPTH}_ansatzEfficientSU2_run${run_id}.json" ]; then
        echo "[$(date '+%F %T')] skip  $dataset run $run_id (done)"
        return 0
    fi
    case $dataset in
        gauss_3class) sizes="--n_train 200 --n_val 100 --n_test 200" ;;
        *)            sizes="--n_train 100 --n_val 50 --n_test 100" ;;
    esac
    echo "[$(date '+%F %T')] start $dataset run $run_id"
    "$PYTHON" parallel_losses_${dataset}_ml_from_Eff.py --run_id "$run_id" --depth $DEPTH --ansatz EfficientSU2 \
        --optimizer COBYLA --maxiter 2000 --shots 1024 $sizes \
        --depol_1q $DEPOL_1Q --depol_2q $DEPOL_2Q --readout_error $READOUT \
        --results_dir "$results" --init_theta_source_dir "$ROOT/init/results_losses_${dataset}_Eff" \
        > "logs/${dataset}_run${run_id}.log" 2>&1
    local rc=$?  # before $(date) below, which would reset $?
    echo "[$(date '+%F %T')] end   $dataset run $run_id (exit $rc)"
}

{
    echo "[$(date '+%F %T')] runner start: $MAX_PARALLEL in parallel, python $PYTHON"
    # Gaussian first: its runs are the longest (noisy LLL: 9 h on average, up to 14 h; circles/moons about 3 h)
    for dataset in gauss_3class circle moon; do
        for run_id in $(seq 1 20); do
            while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
                wait -n
            done
            run_task "$dataset" "$run_id" &
        done
    done
    wait
    echo "[$(date '+%F %T')] runner done: $(ls results_losses_*_ml_from_Eff_noisy/training_times_*.json 2>/dev/null | wc -l)/60 results"
} >> logs/runner.log 2>&1
