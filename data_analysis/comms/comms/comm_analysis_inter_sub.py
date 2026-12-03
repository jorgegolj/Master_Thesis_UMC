import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

subjects = [ 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]                    # Subject idx
window = 15                     # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
group = "HC"                # HC or glioma


# Directory of block samples
data_dir = Path(f"/scratch/users/P103630/data/pp/{group}/comms/windows/")


all_counts = []
mean_counts = []
min_counts = []
max_counts = []

for i, subject in enumerate(subjects):

    # Indexing format
    if group == "glioma":
        sub_idx = f"{subject:04d}"
    elif group == "HC":
        sub_idx = f"{subject:03d}"

    blo_idx = f"{window:03d}"
    
    blo_dir = data_dir / sub_idx  / blo_idx
    print(blo_dir)

    files = sorted(blo_dir.glob("*.ron"))

    n_communities = []

    for file_path in files:

        with open(file_path, "r") as f:
            text = f.read()

        communities = re.findall(r'bits:\s*"([01]+)"', text)

        n_communities.append(len(communities))

    # Store counts for this block size
    all_counts.append(n_communities)

    # Mean and standard deviation across block sizes
    mean_counts.append(np.mean(all_counts[i]))

    #print("mean_counts: ", mean_counts)

    min_counts.append(np.min(all_counts[i]))
    max_counts.append(np.max(all_counts[i]))

	#print("min_counts: ", min_counts)

# Plot
plt.figure(figsize=(8, 5))
plt.plot(
	subjects,
	mean_counts,
	color="#1f77b4",
	linewidth=2,
	label="Mean",
	marker="o"
	)
"""
for i, mean in enumerate(mean_counts):
	plt.text(window_sizes[i], mean_counts[i], mean_counts[i], fontsize=10)
"""
for s, counts in zip(subjects, all_counts):
	
	jitterx = np.random.normal(0, 0.04, len(counts))
	jittery = np.random.normal(0, 0.02, len(counts))
	
	plt.scatter(
		s + jitterx,
        counts + jittery,
        alpha=0.3,
        s=10,
        color="#2A9D8F"
		)

#plt.xscale("log") # optional since samples span several orders of magnitude

plt.rcParams.update({
	"font.size": 12,
	"axes.labelsize": 14,
	"axes.titlesize": 15,
	"legend.fontsize": 11,
	"xtick.labelsize": 11,
	"ytick.labelsize": 11
	})
plt.xlabel("Subject Index")
plt.ylabel("Number of Communities")
plt.title(f"Community Count Across {group}")
plt.grid(
    True,
    which="major",
    linestyle="--",
    alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(f"/scratch/users/P103630/plots/com_analysis/com_analysis_{group}.png", format="png")
plt.show()
