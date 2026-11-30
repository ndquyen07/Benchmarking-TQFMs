#!/bin/bash
# Submit the whole experiment as a chain of job arrays, so that at most MAX_RUNNING tasks run at any time:
# gaussian fix (60 tasks) -> moons (180) -> circles (180) -> gaussian (180).
# Each array starts once every task of the previous one has finished (afterany: also after failures).
# Usage (from the hpc folder on the cluster): bash submit_all.sh

set -euo pipefail

QFM_DIR=/data/ndquyen/qfm
MAX_RUNNING=10

if [ ! -d "$QFM_DIR/results_losses_gaussian_backup_oldnorm" ]; then
    echo "Back up the gaussian results first (run_gaussian_fix.sh overwrites them):" >&2
    echo "  cp -r $QFM_DIR/results_losses_gaussian $QFM_DIR/results_losses_gaussian_backup_oldnorm" >&2
    exit 1
fi
mkdir -p "/data/$USER/logs"

job=$(sbatch --parsable --array=0-59%$MAX_RUNNING run_gaussian_fix.sh)
job=${job%%;*}
echo "gaussian fix: job $job"
for dataset in moons circles gaussian; do
    job=$(sbatch --parsable --array=0-179%$MAX_RUNNING --dependency=afterany:$job \
          -J "tqfm_$dataset" run_new_runs.sh "$dataset")
    job=${job%%;*}
    echo "$dataset: job $job (starts after the previous array)"
done
