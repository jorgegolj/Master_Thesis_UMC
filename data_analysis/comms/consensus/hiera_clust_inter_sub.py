import numpy as np
from pathlib import Path
import re
import h5py

from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform


subjects = [2]   # Subject idx
window = 15                     # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
group = "HC"                    # HC or glioma


# Directory of samples
parent_dir = Path(f"/scratch/users/P103630/data/pp/")

#Output data file 
outfile = (parent_dir / group / "comms" / "windows" / f"{group}_{window:03d}_sec_mcm_data_summary.h5")

# Order matrix entries by hemisphere (left / right)
left_idx = np.arange(0, n_rois, 2)
right_idx = np.arange(1, n_rois, 2)
lr_order = np.concatenate([left_idx, right_idx])

with h5py.File(outfile, "a") as f:

    for subject in subjects:

        all_labels_subject = []

        time_idx = f"{window:03d}"

        #Indexing format
        if group == "glioma":
            sub_idx = f"{subject:04d}"
        elif group == "HC":
            sub_idx = f"{subject:03d}"
        
        #MCMs directory
        data_dir = parent_dir / group / "comms" / "windows" / sub_idx / "parallel_tempering" / time_idx   
        print(data_dir)

        # Get all MCM files
        files = sorted(data_dir.glob("*.ron"))

        # Count number of files for normalisation of consensus
        n_runs = 0

        # Consensus matrix
        consensus = np.zeros((n_rois, n_rois), dtype=float)

        ### Community members extraction ###
        for file_path in files: 

            # Extract all bit strings from this .ron file
            with open(file_path, "r") as ronf:
                text = ronf.read()
            
            communities = re.findall(r'bits:\s*"([01]+)"', text)
            
            # Build label vector
            labels = np.full(n_rois, -1, dtype=int)

            for icc_id, community in enumerate(communities):

                # Convert bitstring into array of 0/1
                members = np.fromiter(community, dtype=np.int8)

                # Re-order based on hemisphere
                members = members[lr_order]

                # Assign community label to members
                labels[members == 1] = icc_id

            #Check that all ROIs are assigned to an ICC
            n_unlabeled = np.sum(labels == -1)

            if n_unlabeled > 0:
                print(f"ERROR: {n_unlabeled} ROIs were not assigned to any ICC")

            #Store labels given per run
            all_labels_subject.append(labels.copy())

            # Add co-occurrences
            consensus += (labels[:, None] == labels[None, :]).astype(float)

            print("contains NaN:", np.isnan(consensus).any())


            n_runs += 1
            
        all_labels_subject = np.array(all_labels_subject)

        # Normaliser
        consensus /= n_runs

        # Distance metric for clustering (lower co-occurrence -> further apart)
        distance = 1 - consensus
        
        # Clustering based on co-occurrence (inverse distance) 
        # up to average number of ICCs found in MCM
        Z = linkage(
            squareform(distance), 
            method="average")

        #Labels each ROI based on which cluster they belong
        consensus_labels = fcluster(
            Z,
            t=clust,
            criterion="maxclust")   


        # Number of clusters
        unique_labels = np.unique(consensus_labels)
        print("Number of clusters:", len(unique_labels))

        # Number of ROI's per cluster
        for label in unique_labels:
            print(f"Cluster {label}:", np.sum(consensus_labels == label), "ROIs")

        # Store data in outfile
        subject_name = f"pt_sub_{sub_idx}"
    
        # Delete old entries if rerunning
        if subject_name in f:
            del f[subject_name]
    
        sub_group = f.create_group(subject_name) 

        sub_group.create_dataset("run_labels", data=all_labels_subject)

        sub_group.create_dataset("consensus", data=consensus)

        sub_group.create_dataset("distance", data=distance)

        sub_group.create_dataset("labels", data=consensus_labels)

        sub_group.create_dataset("linkage", data=Z)

        sub_group.attrs["n_runs"] = n_runs
        sub_group.attrs["subject"] = sub_idx
        sub_group.attrs["window"] = time_idx
    
 
