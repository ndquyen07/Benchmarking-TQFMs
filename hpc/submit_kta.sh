#!/bin/bash
# Submit the KTA experiment as a chain of job arrays, at most MAX_RUNNING tasks running at any time:
# moons (120) -> circles (120) -> gaussian (120). Each array starts after the previous one has finished.
# Usage (from the hpc folder on the cluster): bash submit_kta.sh [job_id_to_wait_for]

set -euo pipefail

QFM_DIR=/data/ndquyen/qfm
MAX_RUNNING=10
AFTER=${1:-}

# Every task needs the init theta saved by the main runs (runs 1-20 x #Layers 1-6)
for dataset in moons circles gaussian; do
    n=0
    for depth in 1 2 3 4 5 6; do
        for run in $(seq 1 20); do
            [ -f "$QFM_DIR/results_losses_$dataset/shared_init_theta_depth${depth}_ansatzEfficientSU2_run${run}.npy" ] && n=$((n + 1))
        done
    done
    if [ "$n" -ne 120 ]; then
        echo "$dataset: only $n/120 init theta files in $QFM_DIR/results_losses_$dataset; wait for the main runs" >&2
        exit 1
    fi
done
grep -q "class KernelTargetAlignmentLoss" src/feature_map.py || { echo "src/feature_map.py has no KTA loss: sync src first" >&2; exit 1; }
mkdir -p "/data/$USER/logs"

job=$AFTER
for dataset in moons circles gaussian; do
    dep=${job:+--dependency=afterany:$job}
    job=$(sbatch --parsable --array=0-119%$MAX_RUNNING $dep -J "tqfm_kta_$dataset" run_kta.sh "$dataset")
    job=${job%%;*}
    echo "$dataset: job $job${dep:+ (starts after the previous job)}"
done
