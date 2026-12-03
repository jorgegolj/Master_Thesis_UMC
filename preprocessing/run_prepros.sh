#!/bin/bash
#SBATCH --job-name=meg_preprocessing
#SBATCH --cpus-per-task=1
#SBATCH --partition=defq
#SBATCH --mem=4GB
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

SUBJECT=0010

#echo "Activating conda environment..."
#source ~/miniconda3/etc/profile.d/conda.sh
#conda activate thesis

echo "Changing directory to working folder"
cd /scratch/users/P103630/preprocessing/

# echo "Running EXTRACT step"
# python preprocessing.py \
#	--task extract \
#	--timeseries /data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/raw/HC/002/sub-mumo002_ses-T0_BNA_full_epoch_run-01.asc \
#	--epoch_start_sample 10000 \
#	--n_minutes 5 \
#	--Fs 1000 \
#	--outfile extract.npy

echo "Running SEGMENT step..."
python preprocessing.py \
	--task segment \
	--timeseries "/scratch/users/P103630/data/raw/glioma/sub-${SUBJECT}_ses-T1_BNA_full_epoch_run-01.asc" \
	--epoch_start_sample 0 \
	--segment_length 1000 \
	--n_minutes 3 \
	--Fs 1000 \
	--outfile "/scratch/users/P103630/data/pp/glioma/segments/180_glioma_${SUBJECT}.npy" 

echo "Running FILTER step..."
python preprocessing.py \
	--task filter \
	--timeseries "/scratch/users/P103630/data/pp/glioma/segments/180_glioma_${SUBJECT}.npy" \
	--thres1 4 \
	--thres2 8 \
	--outfile "/scratch/users/P103630/data/pp/glioma/filtered/theta_180_glioma_${SUBJECT}.npy" 

echo "Running REDUCE step..."
python preprocessing.py \
	--task reduce \
	--timeseries "/scratch/users/P103630/data/pp/glioma/filtered/theta_180_glioma_${SUBJECT}.npy" \
	--idx1 0 \
	--idx2 209 \
	--outfile "/scratch/users/P103630/data/pp/glioma/cortical/210_theta_180_glioma_${SUBJECT}.npy" 

echo "SLURM job finished" 
