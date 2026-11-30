#!/bin/bash
# Submit the SPSA ablation as a chain of job arrays, at most MAX_RUNNING tasks running at any time:
# moons (60) -> circles (60) -> gaussian (60). Each array starts after the previous one has finished.
# Usage (from the hpc folder on the cluster): bash submit_spsa.sh [job_id_to_wait_for] [-- extra args]
#   e.g. after the KTA chain:   bash submit_spsa.sh 34012
#   fixed-step variant:         bash submit_spsa.sh "" -- --learning_rate 0.05 --perturbation 0.01

set -euo pipefail

QFM_DIR=/data/ndquyen/qfm
MAX_RUNNING=10
AFTER=${1:-}
shift || true
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")

# Every task needs the init theta saved by the main runs (runs 1-20 x #Layers 1-3)
for dataset in moons circles gaussian; do
    n=0
    for depth in 1 2 3; do
        for run in $(seq 1 20); do
            [ -f "$QFM_DIR/results_losses_$dataset/shared_init_theta_depth${depth}_ansatzEfficientSU2_run${run}.npy" ] && n=$((n + 1))
        done
    done
    if [ "$n" -ne 60 ]; then
        echo "$dataset: only $n/60 init theta files in $QFM_DIR/results_losses_$dataset" >&2
        exit 1
    fi
done
[ -f parallel_losses_kta.py ] || { echo "parallel_losses_kta.py is missing (parallel_losses_spsa.py imports it)" >&2; exit 1; }
mkdir -p "/data/$USER/logs"

job=$AFTER
for dataset in moons circles gaussian; do
    dep=${job:+--dependency=afterany:$job}
    job=$(sbatch --parsable --array=0-59%$MAX_RUNNING $dep -J "tqfm_spsa_$dataset" run_spsa.sh "$dataset" ${EXTRA[@]+"${EXTRA[@]}"})
    job=${job%%;*}
    echo "$dataset: job $job${dep:+ (starts after the previous job)}"
done
