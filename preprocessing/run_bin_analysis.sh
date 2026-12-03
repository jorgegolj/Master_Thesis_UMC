#!/bin/bash
#SBATCH --job-name=binarise_blocks
#SBATCH --partition=defq
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --nice=2000
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

cd /scratch/users/P103630/preprocessing

python3 binarise_analysis.py
