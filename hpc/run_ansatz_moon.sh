#!/bin/bash
#SBATCH --job-name=tqfm_2moon
#SBATCH --output=/data/%u/logs/tqfm_moon_%j.out
#SBATCH --error=/data/%u/logs/tqfm_moon_%j.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=4096
#SBATCH --array=1-20

# Activate conda environment

export JOB_SCARCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCARCH_PATH"


python3.13 parallel_ansatz_moon.py --run_id ${SLURM_ARRAY_TASK_ID} --depth 2  --maxiter 2000
