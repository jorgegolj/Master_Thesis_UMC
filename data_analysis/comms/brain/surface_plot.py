import numpy as np
import matplotlib.pyplot as plt

from nilearn.datasets import load_fsaverage_data
from nilearn.plotting import plot_surf_roi
from nilearn import datasets
from nilearn.surface import SurfaceImage
from nilearn.surface import vol_to_surf



community_img = "/scratch/users/P103630/plots/brain/community_map_hiera_5_HC002_block035_5_sec_result.nii.gz"

fsaverage = datasets.fetch_surf_fsaverage()

#print(fsaverage.keys())

#print(type(fsaverage["inflated"]))
#print(type(fsaverage["pial"]))


texture_left = vol_to_surf(
    community_img,
    fsaverage["pial_right"]
)

texture_left = np.rint(texture_left).astype(int)

plot_surf_roi(
    surf_mesh=fsaverage["pial_right"],
    roi_map=texture_left,
    bg_map=fsaverage["sulc_right"],
    hemi="right",
    title="Consensus Communities"
)


plt.savefig("/scratch/users/P103630/plots/brain/surface_consensus_block_5_r.pdf", bbox_inches="tight")

plt.close()