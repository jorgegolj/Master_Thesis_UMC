import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
import re
import nibabel as nib
import pandas as pd
import h5py
import seaborn as sns


from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import dendrogram

subject = 1                   # Subject idx
window = 15                     # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
group = "glioma"                # HC or glioma
yeo = "Yeo7"                   #Yeo7 or Yeo17
mask = False                     #True (only if group = glioma) or False

# Load atlas data 
img = nib.load("/home/P103630/plots/brain_maps/BNA_atlas_MNI_1mm.nii.gz")
atlas_data = img.get_fdata()


# Indexing format
if group == "glioma":
    sub_idx = f"{subject:04d}"
elif group == "HC":
    sub_idx = f"{subject:03d}"

# Load mcm summary data
parent_dir = Path(f"/net/beegfs/users/P103630/data/pp/")
data_dir = (parent_dir / group / "comms" / "windows" / f"{group}_{window:03d}_sec_mcm_data_summary.h5")
print(data_dir)
with h5py.File(data_dir, "r") as f:
    consensus_labels = f[f"sub_{sub_idx}/labels"][:]
    consensus = f[f"sub_{sub_idx}/consensus"][:]

#Reverse ordering from hemisphere (left / right -> BNA)
left_idx = np.arange(0, n_rois, 2)
right_idx = np.arange(1, n_rois, 2)
lr_order = np.concatenate([left_idx, right_idx])
inverse_lr_order = np.argsort(lr_order)
consensus_labels_atlas = consensus_labels[inverse_lr_order]
consensus_atlas = consensus[np.ix_(inverse_lr_order, inverse_lr_order)]

#Load mask tumor data
mask_dir = Path(f"/net/beegfs/users/P103630/plots/brain/glioma/{subject:04d}/{window:03d}")
mask_file = nib.load(mask_dir / f"glioma_{subject:04d}_community_map_hiera_mask.nii.gz")
print(mask_dir)
mask_data = mask_file.get_fdata()

#Map the masked ROIs to their atlas index
mask_rois = np.unique(atlas_data[mask_data > 0])
#Remove background
mask_rois = (mask_rois[mask_rois > 0]).astype(int)

#Mask the tumor ROIs in the consensus matrix
consensus_mask = consensus_atlas.copy()
consensus_mask[mask_rois, :] = -1
consensus_mask[:, mask_rois] = -1
consensus_lr_masked = consensus_mask[np.ix_(lr_order, lr_order)]

# Load Yeo atlas
df = pd.read_csv("/home/P103630/subregion_func_network_Yeo_updated.csv")

# Extract values and labels
roi_idx = df["Label"]
subregion = df["subregion_name"]
region = df["region"]
yeo7 = df["Yeo_7network"]
yeo17 = df["Yeo_17network"]

# Stores each ROI and corresponding label as dictionary
roi_to_subregion = dict(zip(roi_idx, subregion))
roi_to_region = dict(zip(roi_idx, region))
roi_to_yeo7 = dict(zip(roi_idx, yeo7))
roi_to_yeo17 = dict(zip(roi_idx, yeo17))

# Maps each ROI to its label
all_rois = np.arange(n_rois).astype(int)
subregion_labels = [roi_to_subregion[roi + 1] for roi in all_rois]
region_labels = [roi_to_region[roi + 1] for roi in all_rois]
yeo7_labels = [roi_to_yeo7[roi + 1] for roi in all_rois]
yeo17_labels = [roi_to_yeo17[roi + 1] for roi in all_rois]

#Buils a table containing all information per ROI
roi_info = pd.DataFrame({
    "Subregion": subregion_labels,
    "Region": region_labels,
    "Community": consensus_labels_atlas[all_rois],
    "Yeo7": yeo7_labels,
    "Yeo17": yeo17_labels})
roi_info["ROI"] = all_rois

#Sort ROI by Yeo network
roi_info_sorted = roi_info.sort_values(f"{yeo}")
yeo_order = roi_info_sorted["ROI"].values

#Save sorted Yeo labels
yeo_sorted = roi_info_sorted[f"{yeo}"].values

yeo7_names = {
    0: "Unclassified",
    1:  "Visual",
    2:  "Somatomotor",
    3:	"Dorsal Attention",
    4:	"Ventral Attention",
    5:	"Limbic",
    6:	"Frontoparietal",
    7:	"Default" }

yeo17_names = {
    0:  "Unclassified", 
    1:	"Visual peripheral",
    2:	"Visual central",
    3:	"Somato-motor A",
    4:	"Somato-motor B",
    5:	"Dorsal attention A",
    6:	"Dorsal attention B",
    7:	"Ventral attention",
    8:	"Salience",
    9:	"Limbic-1",
    10:	"Limbic-2",
    11:	"Control C",
    12:	"Control A",
    13:	"Control B",
    14:	"Default D (Auditory)",
    15:	"Default C",
    16:	"Default A",
    17:	"Default B"}

#Select labels based on Yeo 7 or Yeo 17
if yeo == "Yeo7":
    network_names = [yeo7_names[y] for y in np.unique(yeo_sorted)]
elif yeo == "Yeo17":
    network_names = [yeo17_names[y] for y in np.unique(yeo_sorted)]

ct = pd.crosstab(roi_info["Community"], roi_info[f"{yeo}"])

fig, ax = plt.subplots(figsize=(10,10), layout='constrained')

#Black rows/ columns in masked areas
cmap = plt.cm.viridis.copy()
cmap.set_under("white")

sns.heatmap(ct, cmap=cmap, vmin=1, ax=ax)
ax.set_xticklabels(network_names, rotation=90)

plt.show()

