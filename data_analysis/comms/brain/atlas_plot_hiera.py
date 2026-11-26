import nibabel as nib
import numpy as np
from pathlib import Path
import re
from nilearn import plotting

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re

from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import dendrogram

block_sizes = [10,15,30,60,180]
mean_clust = [18, 17, 16, 15, 14]

n_rois = 210

#Loading atlas 

img = nib.load("/home/P103630/plots/brain_maps/BNA_atlas_MNI_1mm.nii.gz")
atlas_data = img.get_fdata()

print("number of atlas regions:", np.shape(np.unique(atlas_data)))

# Directory of block samples
data_dir = Path(f"/scratch/users/P103630/data/pp/glioma/comms/windows/0001/")

left_idx = np.arange(0, n_rois, 2)
right_idx = np.arange(1, n_rois, 2)
new_order = np.concatenate([left_idx, right_idx])

all_consensus = []
all_distances = []
all_labels = []
all_matrices = []

for block, clust in zip(block_sizes, mean_clust):

    blo_idx = f"{block:03d}"
	
    blo_dir = data_dir / blo_idx

    # Get all .ron files
    files = sorted(blo_dir.glob("*.ron"))

    n_runs = 0


    # Consensus matrix
    consensus = np.zeros((n_rois, n_rois), dtype=float)
    unity = np.full((n_rois, n_rois), 1, dtype=float)

    for file_path in files: 
        with open(file_path, "r") as f:
            text = f.read()
        
        communities = re.findall(r'bits:\s*"([01]+)"', text)
        # Build label vector
        labels = np.full(n_rois, -1, dtype=int)

        for icc_id, community in enumerate(communities):

            # Convert bitstring into array of 0/1
            members = np.fromiter(community, dtype=np.int8)
            #print("old: ", members)
            members=members[new_order]
            #print("new: ", members)
            # Assign community label to members
            labels[members == 1] = icc_id

        # Add co-occurrences
        consensus += (labels[:, None] == labels[None, :]).astype(float)

        n_runs += 1

    # Normalize
    consensus /= n_runs

    distance = unity - consensus
    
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

    #Create the mask for communities
    community_map = np.zeros_like(atlas_data)

    for roi in range(1, n_rois+1):
        community_map[atlas_data == roi] = consensus_labels[roi - 1] + 1

    roi_counts = {}

    for roi in range(1, n_rois + 1):
        roi_counts[roi] = np.sum(atlas_data == roi)

    print("Number of atlas ROIs:", len(roi_counts))
    print("Empty ROIs:",
        sum(v == 0 for v in roi_counts.values()))

    all_consensus.append(consensus)
    all_distances.append(distance)
    all_labels.append(consensus_labels)


    print("community map labels: ", np.unique(community_map))

    community_img = nib.Nifti1Image(
    community_map,
    affine=img.affine,
    header=img.header
    )

    nib.save(community_img, f"/scratch/users/P103630/plots/brain/community_map_hiera_window_{block}.nii.gz")

    plotting.plot_roi(
    community_img,
    title=f"Window {block} | {file_path.stem}"
    )


    display = plotting.plot_roi(
    community_img,
    title=f"Window_{block}_{file_path.stem}"
    )
    
    display.savefig(
    f"community_map_hiera_window_{file_path.stem}.pdf",
    format="pdf"
    )
    

    display.close()