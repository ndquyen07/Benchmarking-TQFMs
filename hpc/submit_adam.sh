#!/bin/bash
# Submit the Adam + parameter-shift experiment (200 tasks, at most MAX_RUNNING running at once).
# Usage (from the hpc folder on the cluster): bash submit_adam.sh [job_id_to_wait_for] [-- extra args]
#   e.g. bash submit_adam.sh                       (defaults: --lr 0.01 --steps 1000)
#        bash submit_adam.sh "" -- --lr 0.02 --steps 500

set -euo pipefail

QFM_DIR=/data/ndquyen/qfm
MAX_RUNNING=10
AFTER=${1:-}
shift || true
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")

# Every task needs the stored COBYLA run: its initial theta and its ML .pkl (data and target states)
for dataset in moons circles gaussian breast_cancer fashion_mnist; do
    n=0
    for depth in 1 2; do
        for run in $(seq 1 20); do
            dir="$QFM_DIR/results_losses_$dataset"
            [ -f "$dir/shared_init_theta_depth${depth}_ansatzEfficientSU2_run${run}.npy" ] && \
                ls "$dir"/tqfm_pre_determine_inner_depth${depth}_ansatzEfficientSU2_*_run${run}.pkl > /dev/null 2>&1 && n=$((n + 1))
        done
    done
    [ "$n" -eq 40 ] || { echo "$dataset: only $n/40 stored runs in $QFM_DIR/results_losses_$dataset" >&2; exit 1; }
done
[ -f "$QFM_DIR/data/fashion_mnist_0vs1.npz" ] || { echo "$QFM_DIR/data/fashion_mnist_0vs1.npz is missing" >&2; exit 1; }
[ -f src/param_shift.py ] || { echo "src/param_shift.py is missing: sync src first" >&2; exit 1; }
for f in parallel_losses_kta.py parallel_losses_real.py; do
    [ -f "$f" ] || { echo "$f is missing (parallel_adam.py imports it)" >&2; exit 1; }
done
mkdir -p "/data/$USER/logs"

dep=${AFTER:+--dependency=afterany:$AFTER}
job=$(sbatch --parsable --array=0-199%$MAX_RUNNING $dep run_adam.sh ${EXTRA[@]+"${EXTRA[@]}"})
echo "adam: job ${job%%;*}${dep:+ (starts after job $AFTER)}"
