import numpy as np
import nibabel as nib
from pathlib import Path
import re
from collections import Counter
from nilearn import plotting

rng = np.random.default_rng(seed=42)

block_sizes = [5,10,15,30,60]

n_rois = 210

dominant_labels = np.full(n_rois, -1, dtype=int)



# Directory of block samples
data_dir = Path(f"/net/beegfs/users/P103630/data/pp/HC/comms/blocks/002")

img = nib.load("/home/P103630/plots/brain_maps/BNA_atlas_MNI_1mm.nii.gz")
atlas_data = img.get_fdata()

community_map = np.zeros_like(atlas_data)

dominant_labels_block = []

for block in block_sizes:

    blo_idx = f"{block:03d}"
	
    blo_dir = data_dir / blo_idx

    # Get all .ron files
    files = sorted(blo_dir.glob("*.ron"))

    n_runs = 0


    block_labels = []

    for file_path in files: 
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

        block_labels.append(labels)

    #print(block_labels)



    roi_icc_counts = [Counter() for _ in range(n_rois)]

    for labels in block_labels:

        for roi, icc in enumerate(labels):
            roi_icc_counts[roi][icc] += 1

    roi_icc_fractions = []

    for roi in range(n_rois):

        total = sum(roi_icc_counts[roi].values())

        fractions = {
            icc: count / total
            for icc, count in roi_icc_counts[roi].items()
        }

        roi_icc_fractions.append(fractions)

    for roi in range(n_rois):

        fractions = roi_icc_fractions[roi]

        # highest occurrence fraction
        max_frac = max(fractions.values())

        # all ICCs achieving this maximum
        candidates = [
            icc
            for icc, frac in fractions.items()
            if frac == max_frac
        ]

        # unique winner
        if len(candidates) == 1:
            dominant_labels[roi] = candidates[0]

        # tie -> random selection
        else:
            dominant_labels[roi] = rng.choice(candidates)
        
        community_map[atlas_data == roi] = dominant_labels[roi]

        community_img = nib.Nifti1Image(
        community_map,
        affine=img.affine,
        header=img.header
        )

    

    display = plotting.plot_roi(
    community_img,
    title=f"Dominant ICC Assignment (Block {block})",
    cmap="Set3",
    colorbar=True
    )   

    display.savefig(f"/scratch/users/P103630/plots/com_analysis/ICC_assignment_block_{block}.pdf", format="pdf")
    
    dominant_labels_block.append(dominant_labels)


#print(dominant_labels_block)
    