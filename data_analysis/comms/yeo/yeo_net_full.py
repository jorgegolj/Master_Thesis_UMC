import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
import re
import nibabel as nib
import pandas as pd
import seaborn as sns

from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import dendrogram

subject = 6
window = 15
clust = 17

img = nib.load("/home/P103630/plots/brain_maps/BNA_atlas_MNI_1mm.nii.gz")
atlas_data = img.get_fdata()



inverse_lr_order = np.argsort(lr_order)
consensus_labels_atlas = consensus_labels[inverse_lr_order]

df = pd.read_csv("/home/P103630/subregion_func_network_Yeo_updated.csv")


roi_idx = df["Label"]
subregion = df["subregion_name"]
region = df["region"]
#yeo17 = df["Yeo_17network"]
yeo7 = df["Yeo7network"]

roi_to_subregion = dict(
    zip(roi_idx, subregion)
    )

roi_to_region = dict(
    zip(roi_idx, region)
    )

roi_to_yeo7 = dict(
    zip(roi_idx, yeo7)
    )

all_rois = np.arange(n_rois).astype(int)

subregion_labels = [
    roi_to_subregion[roi + 1]
    for roi in all_rois
    ]

region_labels = [
    roi_to_region[roi + 1]
    for roi in all_rois
    ]

yeo7_labels = [
    roi_to_yeo7[roi + 1]
    for roi in all_rois
    ]

roi_info = pd.DataFrame({
    "Subregion": subregion_labels,
    "Region": region_labels,
    "Community": consensus_labels_atlas[all_rois],
    "Yeo7": yeo7_labels
})

roi_info = roi_info[roi_info["Yeo7"] > 0]

ct = pd.crosstab(
    roi_info["Community"],
    roi_info["Yeo7"]
)

#print(ct)

ax = sns.heatmap(
    ct,
    cmap="Blues"
)

ax.invert_yaxis()
#plt.savefig(f"/scratch/users/P103630/plots/yeo/sub_{subject:03d}_HC_yeo.pdf", format="pdf")
plt.show()