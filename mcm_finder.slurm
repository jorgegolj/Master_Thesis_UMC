#!/bin/bash
#SBATCH --job-name=mcm_finder
#SBATCH --cpus-per-task=1
#SBATCH --partition=defq
#SBATCH --mem=500MB
#SBATCH --time=04:00:00
#SBATCH --array=0
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

cd /scratch/users/P103630/masters-project


SUBJECTS=(2)
SUBJECT="${SUBJECTS[$SLURM_ARRAY_TASK_ID]}"

# Select algorithm, group, subjects, and window size
./target/release/mcm-finder-test adaptive-greedy \
    --group HC \
    --subjects "$SUBJECT" \
    --window-size 15


