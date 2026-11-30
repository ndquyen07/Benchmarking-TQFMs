#!/bin/bash
# Submit the noisy ML experiment (60 tasks, at most MAX_RUNNING running at once).
# Usage (from the hpc code folder on the cluster, where parallel_training.py lives): bash submit_ml_noisy.sh [job_id_to_wait_for]

set -euo pipefail

QFM_DIR=/data/ndquyen/qfm
MAX_RUNNING=10
AFTER=${1:-}

# Code: the ML wrappers and the LLL targets they reuse, the shared training module of the noisy LLL runs,
# the shot/noise simulation
for f in parallel_training.py parallel_losses_{gauss_3class,circle,moon}_ml_from_Eff.py run_ml_noisy.sh \
         fixed_targets.py noisy_lll_targets.json src/feature_map_shots.py src/shot_simulation.py; do
    [ -f "$f" ] || { echo "$f is missing" >&2; exit 1; }
done
echo "parallel_training.py: $(md5sum parallel_training.py | cut -c1-32), modified $(date -r parallel_training.py '+%Y-%m-%d %H:%M')"

# Every task starts from the initial theta of the noisy LLL run (results_losses_<dataset>_Eff, #Layers 4, runs 1-20)
for dataset in gauss_3class circle moon; do
    n=0
    for run in $(seq 1 20); do
        [ -f "$QFM_DIR/results_losses_${dataset}_Eff/shared_init_theta_depth4_ansatzEfficientSU2_run${run}.npy" ] && n=$((n + 1))
    done
    [ "$n" -eq 20 ] || { echo "$dataset: only $n/20 initial thetas in $QFM_DIR/results_losses_${dataset}_Eff" >&2; exit 1; }
done

# Noise settings printed by the noisy LLL runs (for comparison with run_ml_noisy.sh; informational only)
grep -h "noise model" /data/$USER/logs/tqfm_circle_loglik_*.out /data/$USER/logs/tqfm_gauss_loglik_*.out 2>/dev/null \
    | sort | uniq -c | head -5 || true

mkdir -p "/data/$USER/logs"
dep=${AFTER:+--dependency=afterany:$AFTER}
job=$(sbatch --parsable --array=0-59%$MAX_RUNNING $dep run_ml_noisy.sh)
echo "ml_noisy: job ${job%%;*}${dep:+ (starts after job $AFTER)}"
