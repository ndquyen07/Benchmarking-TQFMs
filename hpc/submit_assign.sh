#!/bin/bash
# Submit the target-assignment experiment as a chain of job arrays, at most MAX_RUNNING tasks running at any time:
# moons (40) -> circles (40) -> gaussian (40). Each array starts after the previous one has finished.
# Usage (from the hpc folder on the cluster): bash submit_assign.sh [job_id_to_wait_for]

set -euo pipefail

QFM_DIR=/data/ndquyen/qfm
MAX_RUNNING=10
AFTER=${1:-}

for dataset in moons circles gaussian; do
    n=$(ls "$QFM_DIR/results_losses_$dataset"/shared_init_theta_depth[12]_ansatzEfficientSU2_run{1..20}.npy 2>/dev/null | wc -l)
    [ "$n" -eq 40 ] || { echo "$dataset: only $n/40 init theta files in $QFM_DIR/results_losses_$dataset" >&2; exit 1; }
done
[ -f parallel_losses_kta.py ] || { echo "parallel_losses_kta.py is missing (parallel_assign.py imports it)" >&2; exit 1; }
mkdir -p "/data/$USER/logs"

job=$AFTER
for dataset in moons circles gaussian; do
    dep=${job:+--dependency=afterany:$job}
    job=$(sbatch --parsable --array=0-39%$MAX_RUNNING $dep -J "tqfm_assign_$dataset" run_assign.sh "$dataset")
    job=${job%%;*}
    echo "$dataset: job $job${dep:+ (starts after the previous job)}"
done
