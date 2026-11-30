#!/bin/bash
# Every target assignment for ML and LLL (parallel_assign.py), noise-free, #Layers 1, runs 1-20 on gaussian, circles,
# moons, on a machine without a scheduler (run_assign.sh is the SLURM version): 60 tasks, at most MAX_PARALLEL at once,
# each training its 12 (moons, circles) or 24 (gaussian) assignments x 2 losses one after the other on one thread.
#
# Layout (everything below the folder of this script):
#   parallel_assign.py, parallel_losses_kta.py, src/
#   results_losses_<dataset>/   stored #Layers-1 runs 1-20: shared_init_theta_depth1_*.npy and the ML and LLL tqfm_*.pkl
#   results_assign_<dataset>/   (output)    logs_assign/   (one log per task + runner.log)
#
# Usage: screen -dmS assign bash run_assign_local.sh    (survives logout; screen -r assign to look)
# Finished tasks are skipped and an interrupted task keeps the trainings it had finished, so the same command resumes.

set -uo pipefail

MAX_PARALLEL=${MAX_PARALLEL:-10}
PYTHON=${PYTHON:-$HOME/miniconda3/envs/svqsvm/bin/python}
DEPTH=1

cd "$(dirname "$0")"
ROOT=$(pwd)
mkdir -p logs_assign
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_task() {
    local dataset=$1 run_id=$2
    if [ -f "$ROOT/results_assign_$dataset/assign_depth${DEPTH}_ansatzEfficientSU2_run${run_id}.json" ]; then
        echo "[$(date '+%F %T')] skip  $dataset run $run_id (done)"
        return 0
    fi
    echo "[$(date '+%F %T')] start $dataset run $run_id"
    "$PYTHON" -u parallel_assign.py --dataset "$dataset" --run_id "$run_id" --depth $DEPTH --workers 1 \
        --qfm_dir "$ROOT" >> "logs_assign/${dataset}_run${run_id}.log" 2>&1
    local rc=$?  # before $(date) below, which would reset $?
    echo "[$(date '+%F %T')] end   $dataset run $run_id (exit $rc)"
}

{
    echo "[$(date '+%F %T')] runner start: $MAX_PARALLEL in parallel, python $PYTHON"
    # Gaussian first: 48 trainings per task, each ~3x longer than on moons and circles (stored runs: ~600 s vs ~200 s)
    for dataset in gaussian circles moons; do
        for run_id in $(seq 1 20); do
            while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
                wait -n
            done
            run_task "$dataset" "$run_id" &
        done
    done
    wait
    echo "[$(date '+%F %T')] runner done: $(ls results_assign_*/assign_depth${DEPTH}_*.json 2>/dev/null | wc -l)/60 tasks"
} >> logs_assign/runner.log 2>&1
