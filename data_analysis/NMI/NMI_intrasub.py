import numpy as np 
import re

from pathlib import Path
from sklearn.metrics import normalized_mutual_info_score
import matplotlib.pyplot as plt


subjects = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
window = 15
data_dir = Path(f"/scratch/users/P103630/data/pp/glioma/comms/windows/")

for subject in subjects: 

    sub_idx = f"{subject:04d}"
    window_idx = f"{window:03d}"
    
    sub_dir = data_dir / sub_idx / window_idx

    print(sub_dir)

    # Get all .ron files
    files = sorted(sub_dir.glob(f"*.ron"))

    # Determine system size from first file
    with open(files[0], "r") as f:
        text = f.read()

    communities = re.findall(r'bits:\s*"([01]+)"', text)

    n_rois = len(communities[0])

    roi_nmi = np.zeros((n_rois, n_rois))

    left_idx = np.arange(0, 210, 2)
    right_idx = np.arange(1, 210, 2)
    lr_order = np.concatenate([left_idx, right_idx])

    all_labels = []

    for file_path in files:

        # Extract all bit strings from this .ron file
        with open(file_path, "r") as f:
            text = f.read()

        communities = re.findall(r'bits:\s*"([01]+)"', text)

        # Build label vector
        labels = np.full(n_rois, -1, dtype=int)

        
        for icc_id, community in enumerate(communities):

            # Convert bitstring into array of 0/1
            members = np.fromiter(map(int, community), dtype=np.int8)
            #print("old: ", members)
            members=members[lr_order]
            #print("new: ", members)
            # Assign community label to members
            labels[members == 1] = icc_id

        all_labels.append(labels.copy())


    n_partitions = len(all_labels)

    #print(n_partitions)

    pairwise_nmis = []

    nmi_matrix = np.zeros((n_partitions, n_partitions))

    for i in range(n_partitions):
        for j in range(i + 1, n_partitions):

            nmi = normalized_mutual_info_score(
                all_labels[i],
                all_labels[j]
                )

            pairwise_nmis.append(nmi)

            nmi_matrix[i, j] = nmi
            nmi_matrix[j, i] = nmi

    np.fill_diagonal(nmi_matrix, 1.0)

    np.savetxt(f"/scratch/users/P103630/plots/NMI/glioma/glio_self_{subject:04d}_{window}_sec_nmi.csv", pairwise_nmis, delimiter=",")

    plt.figure(figsize=(8, 8))
    im = plt.imshow(nmi_matrix,
                    cmap="viridis",
                    vmin=0,
                    vmax=1)

    plt.title(f"Pairwise Intrasubject NMI Matrix (Glioma {subject:04d})")
    plt.xlabel("Partition i")
    plt.ylabel("Partition j")
    plt.savefig(f"/scratch/users/P103630/plots/NMI/glioma/glio_self_{subject:04d}_{window}_sec_nmi.pdf", format="pdf")
#plt.show()
