#!/bin/bash
# Noisy KTA experiment (kernel-target alignment loss on the shot-estimated training kernel, shots + hardware noise, #Layers 4, runs 1-20 on
# gaussian, circles, moons) on a machine without a scheduler: 60 tasks, at most MAX_PARALLEL at once, one thread each.
# Same settings as the noisy ML runs (run_ml_noisy_local.sh) apart from the loss (and as the noisy DL runs, run_dl_noisy_local.sh).
#
# Layout (everything below the folder of this script):
#   parallel_training.py, parallel_losses_*_kta_from_Eff.py, src/
#   init/results_losses_<dataset>_Eff/shared_init_theta_depth4_ansatzEfficientSU2_run<r>.npy
#   results_losses_<dataset>_kta_from_Eff_noisy/   (output)    logs_kta/   (one log per task + runner.log)
#
# Usage: screen -dmS kta_noisy bash run_kta_noisy_local.sh    (survives logout; screen -r kta_noisy to look)
# Tasks whose results already exist are skipped, so the same command resumes after an interruption
# (a task that was running when interrupted starts again from the beginning).

set -uo pipefail

MAX_PARALLEL=${MAX_PARALLEL:-10}
PYTHON=${PYTHON:-$HOME/miniconda3/envs/svqsvm/bin/python}
DEPTH=4
DEPOL_1Q=0.001      # depolarizing error prob, 1-qubit gates (ry, rz)    } as in the noisy LLL and ML runs
DEPOL_2Q=0.01       # depolarizing error prob, 2-qubit gates (cx)        }
READOUT=0.01        # symmetric readout error prob                       }

cd "$(dirname "$0")"
ROOT=$(pwd)
mkdir -p logs_kta
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1  # Aer and numpy: one thread
export PYTHONPATH=$ROOT

run_task() {
    local dataset=$1 run_id=$2 sizes
    local results=$ROOT/results_losses_${dataset}_kta_from_Eff_noisy
    if [ -f "$results/training_times_depth${DEPTH}_ansatzEfficientSU2_run${run_id}.json" ]; then
        echo "[$(date '+%F %T')] skip  $dataset run $run_id (done)"
        return 0
    fi
    case $dataset in
        gauss_3class) sizes="--n_train 200 --n_val 100 --n_test 200" ;;
        *)            sizes="--n_train 100 --n_val 50 --n_test 100" ;;
    esac
    echo "[$(date '+%F %T')] start $dataset run $run_id"
    "$PYTHON" -u parallel_losses_${dataset}_kta_from_Eff.py --run_id "$run_id" --depth $DEPTH --ansatz EfficientSU2 \
        --optimizer COBYLA --maxiter 2000 --shots 1024 $sizes \
        --depol_1q $DEPOL_1Q --depol_2q $DEPOL_2Q --readout_error $READOUT \
        --results_dir "$results" --init_theta_source_dir "$ROOT/init/results_losses_${dataset}_Eff" \
        > "logs_kta/${dataset}_run${run_id}.log" 2>&1
    local rc=$?  # before $(date) below, which would reset $?
    echo "[$(date '+%F %T')] end   $dataset run $run_id (exit $rc)"
}

{
    echo "[$(date '+%F %T')] runner start: $MAX_PARALLEL in parallel, python $PYTHON"
    # Gaussian first: its runs are the longest (~19900 vs ~4950 kernel circuits per loss evaluation; in the DL runs ~85-130 s vs ~20-25 s)
    for dataset in gauss_3class circle moon; do
        for run_id in $(seq 1 20); do
            while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
                wait -n
            done
            run_task "$dataset" "$run_id" &
        done
    done
    wait
    echo "[$(date '+%F %T')] runner done: $(ls results_losses_*_kta_from_Eff_noisy/training_times_*.json 2>/dev/null | wc -l)/60 results"
} >> logs_kta/runner.log 2>&1
