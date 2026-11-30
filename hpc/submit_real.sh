#!/bin/bash
# Submit the real-data experiment as a chain of job arrays, at most MAX_RUNNING tasks running at any time:
# breast_cancer (120) -> fashion_mnist (120). Each array starts after the previous one has finished.
# Usage (from the hpc folder on the cluster): bash submit_real.sh [job_id_to_wait_for]
#   e.g. after the KTA chain:   bash submit_real.sh 34146

set -euo pipefail

QFM_DIR=/data/ndquyen/qfm
MAX_RUNNING=10
AFTER=${1:-}

[ -f "$QFM_DIR/data/fashion_mnist_0vs1.npz" ] || {
    echo "$QFM_DIR/data/fashion_mnist_0vs1.npz is missing (build it with prepare_fashion_mnist.py)" >&2; exit 1; }
grep -q "class KernelTargetAlignmentLoss" src/feature_map.py || { echo "src/feature_map.py has no KTA loss: sync src first" >&2; exit 1; }
mkdir -p "/data/$USER/logs"

job=$AFTER
for dataset in breast_cancer fashion_mnist; do
    dep=${job:+--dependency=afterany:$job}
    job=$(sbatch --parsable --array=0-119%$MAX_RUNNING $dep -J "tqfm_$dataset" run_real.sh "$dataset")
    job=${job%%;*}
    echo "$dataset: job $job${dep:+ (starts after the previous job)}"
done
