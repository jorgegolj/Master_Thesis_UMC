import numpy as np 
import re
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import normalized_mutual_info_score
from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform


window = 15
clust = 17
subjects = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

n_rois = 210

# Directory of block samples
data_dir = Path(f"/scratch/users/P103630/data/pp/glioma/comms/windows/")

left_idx = np.arange(0, n_rois, 2)
right_idx = np.arange(1, n_rois, 2)
new_order = np.concatenate([left_idx, right_idx])

all_labels = {}

for subject in subjects:

    sub_idx = f"{subject:04d}"

    all_labels[f"sub_{sub_idx}"] = []

    blo_idx = f"{window:03d}"
	
    blo_dir = data_dir / sub_idx / blo_idx

    print(blo_dir)

    # Get all .ron files
    files = sorted(blo_dir.glob("*.ron"))

    for file_path in files: 
        with open(file_path, "r") as f:
            text = f.read()

        communities = re.findall(r'bits:\s*"([01]+)"', text)
        # Build label vector
        labels = np.full(n_rois, -1, dtype=int)

        for icc_id, community in enumerate(communities):

            # Convert bitstring into array of 0/1
            members = np.fromiter(map(int, community), dtype=np.int8)
            #print("old: ", members)
            members=members[new_order]
            #print("new: ", members)
            # Assign community label to members
            labels[members == 1] = icc_id

        all_labels[f"sub_{sub_idx}"].append(labels.copy())

n_subjects = len(subjects)

subject_nmi = np.zeros((n_subjects, n_subjects))

for i, sub_i in enumerate(subjects):

    labels_i = all_labels[f"sub_{sub_i:04d}"]

    for j in range(i, n_subjects):

        sub_j = subjects[j]

        labels_j = all_labels[f"sub_{sub_j:04d}"]

        cross_nmis = []

        for part_i in labels_i:
            for part_j in labels_j:

                cross_nmis.append(
                    normalized_mutual_info_score(
                        part_i,
                        part_j
                    )
                )

        subject_nmi[i, j] = np.mean(cross_nmis)


np.savetxt(f"/scratch/users/P103630/plots/NMI/glioma/intersub_glio_{window}_sec_nmi_mean.csv", subject_nmi, delimiter=",")

fig = plt.figure(figsize=(8, 8))
im = plt.imshow(subject_nmi,
                cmap="viridis",
                vmin=0,
                vmax=1)

                
cbar = fig.colorbar(im)

plt.title(f"Pairwise Intersubject NMI Matrix")
plt.xlabel("Partition i")
plt.ylabel("Partition j")
plt.savefig(f"/scratch/users/P103630/plots/NMI/glioma/intersub_glio_{window}_sec_nmi_mean.pdf", format="pdf")
plt.show()