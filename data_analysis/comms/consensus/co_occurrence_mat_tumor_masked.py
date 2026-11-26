import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
import re
import nibabel as nib
import pandas as pd
import seaborn as sns
import h5py

from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import dendrogram

subjects = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]                   # Subject idx
window = 15                     # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
group = "glioma"                    # HC or glioma

# Load atlas data 
img = nib.load("/home/P103630/plots/brain_maps/BNA_atlas_MNI_1mm.nii.gz")
atlas_data = img.get_fdata()

def co_tumor_mask(subject, window=window, clust=clust, n_rois=210, group=group):
    # Indexing format
    if group == "glioma":
        sub_idx = f"{subject:04d}"
    elif group == "HC":
        sub_idx = f"{subject:03d}"

    #Load mask tumor data
    mask_dir = Path(f"/net/beegfs/users/P103630/plots/brain/glioma/{subject:04d}/{window:03d}")
    mask_file = nib.load(mask_dir / f"glioma_{subject:04d}_community_map_hiera_mask.nii.gz")
    print(mask_dir)
    mask_data = mask_file.get_fdata()

    # Load mcm summary data
    parent_dir = Path(f"/net/beegfs/users/P103630/data/pp/")
    data_dir = (parent_dir / group / "comms" / "windows" / f"{group}_{window:03d}_sec_mcm_data_summary.h5")
    print(data_dir)
    with h5py.File(data_dir, "r") as f:
        consensus_labels = f[f"sub_{sub_idx}/labels"][:]
        consensus = f[f"sub_{sub_idx}/consensus"][:]

    # Reverse ordering from hemisphere (left / right -> BNA)
    left_idx = np.arange(0, n_rois, 2)
    right_idx = np.arange(1, n_rois, 2)
    lr_order = np.concatenate([left_idx, right_idx])
    inverse_lr_order = np.argsort(lr_order)
    consensus_labels_atlas = consensus_labels[inverse_lr_order]
    consensus_atlas = consensus[np.ix_(inverse_lr_order, inverse_lr_order)]

    #Map the masked ROIs to their atlas index
    mask_rois = np.unique(atlas_data[mask_data > 0])
    #Remove background
    mask_rois = (mask_rois[mask_rois > 0]).astype(int)

    #Mask the tumor ROIs in the consensus matrix
    consensus_plot = consensus_atlas.copy()
    consensus_plot[mask_rois, :] = -1
    consensus_plot[:, mask_rois] = -1
    consensus_lr_masked = consensus_plot[np.ix_(lr_order, lr_order)]

    #Plotting
    fig, ax = plt.subplots(figsize=(10,10), layout='constrained')

    #Black rows/ columns in masked areas
    cmap = plt.cm.viridis.copy()
    cmap.set_under("black")

    im = ax.imshow(
        consensus_lr_masked,
        cmap=cmap,
        vmin=0,
        vmax=1)

    ax.set_xlabel("ROI")
    ax.set_ylabel("ROI")

    plt.suptitle(f"Consensus Matrix with Masked Tumor Regions ({group} = {sub_idx})")
    plt.savefig(f"/scratch/users/P103630/plots/consensus_mat/{group}_{subject:04d}_consensus_mat_masked_lr.pdf", format="pdf")
    plt.show()

for sub in subjects:
    co_tumor_mask(sub)