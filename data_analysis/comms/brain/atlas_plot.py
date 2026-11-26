import nibabel as nib
import numpy as np
from pathlib import Path
import re
from nilearn import plotting


#Loading atlas 

img = nib.load("/home/P103630/BNA_atlas_MNI_1mm.nii.gz")
atlas_data = img.get_fdata()

print("number of atlas regions:", np.shape(np.unique(atlas_data)))

#Loading communtiy data
# Folder containing all community files
data_dir = Path(f"/home/P103630/data/pp/HC/comms/002/SA_longer/")

# Get all .ron files
files = sorted(data_dir.glob("*.ron"))


print("Num Files:",len(files))

# Determine system size from first file
with open(files[0], "r") as f:
    text = f.read()

communities = re.findall(r'bits:\s*"([01]+)"', text)

n_rois = len(communities[0])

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

        # Assign community label to members
        labels[members == 1] = icc_id


#Create the mask for communities
community_map = np.zeros_like(atlas_data)

for roi in range(n_rois):
        community_map[atlas_data == roi] = labels[roi]


print("community map labels: ", np.unique(community_map))

community_img = nib.Nifti1Image(
community_map,
affine=img.affine,
header=img.header
)

#nib.save(community_img, "community_map.nii.gz")

plotting.plot_roi(
community_img,
title="Detected Communities"
)


plotting.show()