import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re

from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import dendrogram

block_sizes = [5,10,15,30,60,180]
mean_clust = [19,18, 17, 16, 15, 14]

n_rois = 210

# Directory of block samples
data_dir = Path(f"/scratch/users/P103630/data/pp/HC/comms/windows/002/")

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

        #Check that all ROIs are assigned to an ICC
        n_unlabeled = np.sum(labels == -1)

        if n_unlabeled > 0:
            print(f"ERROR: {n_unlabeled} ROIs were not assigned to any ICC")

        # Add co-occurrences
        consensus += (labels[:, None] == labels[None, :]).astype(float)

        #print("contains NaN:", np.isnan(consensus).any())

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

    all_consensus.append(consensus)
    all_distances.append(distance)
    all_labels.append(consensus_labels)

    order = np.argsort(consensus_labels)
    #print(order)

    sorted_matrix = consensus[np.ix_(order, order)]

    #sorted_matrix = consensus

    all_matrices.append(sorted_matrix)
    """
    plt.figure(figsize=(8,8))

    plt.imshow(
        sorted_matrix,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    plt.colorbar(
        label="Co-occurrence"
    )
    

    plt.title("ROIs ordered by consensus cluster")
    plt.show()
    """
    """
    #Dendogram clustering algorithm
    plt.figure(figsize=(12,6))

    dendrogram(
        Z,
        no_labels=True
    )

    plt.xlabel("ROI")
    plt.ylabel("Distance")
    plt.show()
    """
#print(all_labels)

# Plot

fig = plt.figure(figsize=(15,10))

# 2 rows, 6 columns
gs = fig.add_gridspec(
    2, 
    6,
    wspace=0.5, # horizontal spacing
    #hspace=0.35 # vertical spacing  
    )

# Top row: 3 equally spaced plots
ax1 = fig.add_subplot(gs[0, 0:2]) # block 5
ax2 = fig.add_subplot(gs[0, 2:4]) # block 10
ax3 = fig.add_subplot(gs[0, 4:6]) # block 15

# Bottom row: centered
ax4 = fig.add_subplot(gs[1, 0:2]) # block 30
ax5 = fig.add_subplot(gs[1, 2:4]) # block 60
ax6 = fig.add_subplot(gs[1, 4:6]) # block 60

axes = [ax1, ax2, ax3, ax4, ax5, ax6]


for i, (matrices, block) in enumerate(zip(all_matrices, block_sizes)):

    im = axes[i].imshow(
        matrices,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    axes[i].set_title(
        f"Block size = {block}"
    )

    axes[i].set_xlabel("Sorted Idx")

    if i % 3 == 0:
        axes[i].set_ylabel("Sorted Idx")

cbar = fig.colorbar(im, ax=axes, shrink=0.7)
cbar.set_label("Distance")
plt.suptitle("ROIs Ordered by Consensus Cluster (HC=002)", fontsize=16)
plt.savefig(f"/scratch/users/P103630/plots/consensus_mat/HC_002_consensus_cluster_windows_lr.pdf", format="pdf")
#plt.tight_layout()
plt.show()


