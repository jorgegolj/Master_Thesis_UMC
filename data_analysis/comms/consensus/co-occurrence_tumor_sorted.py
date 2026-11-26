import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
import re
import nibabel as nib
import pandas as pd

from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import dendrogram

subject = 1
window = 15
clust = 17

img = nib.load("/home/P103630/plots/brain_maps/BNA_atlas_MNI_1mm.nii.gz")
atlas_data = img.get_fdata()


# Folder containing all community files
data_dir = Path(f"/scratch/users/P103630/data/pp/glioma/comms/windows/{subject:04d}/{window:03d}")
mask_dir = Path(f"/scratch/users/P103630/plots/brain/glioma/{subject:04d}/{window:03d}")

# Get all .ron files
files = sorted(data_dir.glob(f"*.ron"))

mask_data = mask_file.get_fdata()

print("Num Files:",len(files))

# Determine system size from first file
with open(files[0], "r") as f:
    text = f.read()

communities = re.findall(r'bits:\s*"([01]+)"', text)

n_rois = len(communities[0])

# Consensus matrix
consensus = np.zeros((n_rois, n_rois), dtype=float)

n_runs = 0

left_idx = np.arange(0, 210, 2)
right_idx = np.arange(1, 210, 2)
lr_order = np.concatenate([left_idx, right_idx])

for file_path in files:

    # Extract all bit strings from this .ron file
    with open(file_path, "r") as f:
        text = f.read()

    communities = re.findall(r'bits:\s*"([01]+)"', text)

    # Build label vector
    labels = np.full(n_rois, -1, dtype=int)

    for icc_id, community in enumerate(communities):

        # Convert bitstring into array of 0/1
        members = np.fromiter(community, dtype=np.int8)
        #print("old: ", members)
        members=members[lr_order]
        #print("new: ", members)
        # Assign community label to members
        labels[members == 1] = icc_id

    # reorder ROIs here
    #labels = labels[new_order]


    #print(labels)
    # Add co-occurrences
    consensus += (labels[:, None] == labels[None, :]).astype(float)

    n_runs += 1

# Normalize
consensus /= n_runs

distance = 1 - consensus
    
Z = linkage(
squareform(distance),
method="average"
)

#print(Z)

consensus_labels = fcluster(
Z,
t=clust,
criterion="maxclust"
)  


unique_labels = np.unique(consensus_labels)

print(
    "Number of clusters:",
    len(unique_labels)
)

for label in unique_labels:
    print(
        f"Cluster {label}:",
        np.sum(consensus_labels == label),
        "ROIs"
    )

#Masked ROIs

print(mask_data.shape)
print(atlas_data.shape)

mask_rois = np.unique(atlas_data[mask_data > 0])

#remove background
mask_rois = (mask_rois[mask_rois > 0]).astype(int)

print(mask_rois)

all_rois = np.arange(n_rois)

non_mask_rois = np.setdiff1d(
    all_rois,
    mask_rois
)


new_order = np.concatenate([
    mask_rois,
    non_mask_rois
])


consensus_reordered = consensus[
    np.ix_(new_order, new_order)
]

inverse_lr_order = np.argsort(lr_order)
consensus_labels_atlas = consensus_labels[inverse_lr_order]

df = pd.read_csv("/home/P103630/subregion_func_network_Yeo_updated.csv")

print(df.columns)

roi_idx = df["Label"]
subregion = df["subregion_name"]
region = df["region"]

roi_to_subregion = dict(
    zip(df["Label"], df["subregion_name"])
)

roi_to_region = dict(
    zip(df["Label"], df["region"])
)

subregion_labels = [
    roi_to_subregion[roi]
    for roi in mask_rois
]

region_labels = [
    roi_to_region[roi]
    for roi in mask_rois
]

roi_info = pd.DataFrame({
    "Tumor ROI": mask_rois,
    "Subregion": subregion_labels,
    "Region": region_labels,
    "Community": consensus_labels_atlas[mask_rois - 1]
})


print(roi_info.head())

roi_info.to_csv(f"/scratch/users/P103630/plots/consensus_mat/BNA_labels/subject_{subject:04d}_glioma_hiera_roi_info.csv", index=False)

plt.figure(figsize=(8,8))

im = plt.imshow(
    consensus_reordered,
    cmap="viridis",
    vmin=0,
    vmax=1,
)


plt.colorbar(
    im,
    label="Fraction of runs in same ICC"
)

n_tumor = len(mask_rois)

plt.axhline(
    n_tumor - 0.5,
    color="white",
    linewidth=2
)

plt.axvline(
    n_tumor - 0.5,
    color="white",
    linewidth=2
)

plt.xticks(
    [n_tumor/2,
     n_tumor + (n_rois-n_tumor)/2],
    ["Tumor", "Non-tumor"]
)

plt.yticks(
    [n_tumor/2,
     n_tumor + (n_rois-n_tumor)/2],
    ["Tumor", "Non-tumor"]
)


plt.title("Consensus Matrix")
plt.savefig(f"/scratch/users/P103630/plots/consensus_mat/sub_{subject:04d}_glioma_consensus_mat_hiera_mask_lr.pdf", format="pdf")
#plt.tight_layout()
#plt.show()


