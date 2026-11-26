#!/bin/bash

#SBATCH --job-name=data_split
#SBATCH --partition=defq
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --nice=2000

#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e

echo "Starting job"
date

# Activate environment
#source ~/miniconda3/etc/profile.d/conda.sh
#conda activate thesis

# Go to project directory
cd /home/P103630/data/pp/HC/binarised/

echo "Running conversion script..."
python data_split_block.py

echo "Finished"
date
