import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re

subject=2


# Folder containing all community files
data_dir = Path(f"/scratch/users/P103630/data/pp/HC/comms/windows/002/adaptive_annealing/015/")

# Get all .ron files
files = sorted(data_dir.glob("HC_002*"))

print("Num Files:",len(files))

# Determine system size from first file
with open(files[0], "r") as f:
    text = f.read()

communities = re.findall(r'bits:\s*"([01]+)"', text)

n_rois = 210

# Consensus matrix
consensus = np.zeros((n_rois, n_rois), dtype=float)

n_runs = 0

left_idx = np.arange(0, 210, 2)
right_idx = np.arange(1, 210, 2)
new_order = np.concatenate([left_idx, right_idx])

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
        #print("old: ", members)
        members=members[new_order]
        #print("new: ", members)
        # Assign community label to members
        labels[members == 1] = icc_id

    # reorder ROIs here
    #labels = labels[new_order]


    #print(labels)
    # Add co-occurrences
    consensus += (labels[:, None] == labels[None, :]).astype(float)

    n_runs += 1

# Normalize
consensus /= n_runs

#np.save("HC_consensus_mat.npy", consensus)
#np.savetxt("HC_consensus_mat.csv", consensus, delimiter=",")

# Plot
plt.figure(figsize=(8, 8))
im = plt.imshow(consensus,
                cmap="viridis",
                vmin=0,
                vmax=1)

plt.colorbar(im,
             label="Fraction of runs in same ICC")

plt.title("Consensus Matrix")
plt.xlabel("ROI")
plt.ylabel("ROI")
#plt.savefig(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/comms/HC_consensus_mat_boot_concat_lr.pdf", format="pdf")
plt.tight_layout()
plt.show()


