import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

subjects = [2,3,4,5,6,8,9,10]

# Directory of bootstrap samples
data_dir = Path(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/comms/bootstrap")

all_counts = []

for subject in subjects:

	sub_idx = f"{subject:03d}"
	
	sub_dir = data_dir / sub_idx

	files = sorted(sub_dir.glob("*.ron"))

	n_communities = []

	for file_path in files:

		with open(file_path, "r") as f:
			text = f.read()

		communities = re.findall(r'bits:\s*"([01]+)"', text)

		n_communities.append(len(communities))
	
	# Store counts for this subject
	all_counts.append(n_communities)


# Shape: (n_subjects, n_samples)
all_counts = np.array(all_counts)

conc_dir = data_dir / "concat"

files = sorted(conc_dir.glob("*.ron"))

n_comms = []

for file_path in files:

	with open(file_path, "r") as f:
		text = f.read()

	comms = re.findall(r'bits:\s*"([01]+)"', text)

	n_comms.append(len(comms))


all_concats = np.array(n_comms)


# Mean and standard deviation across subjects
mean_counts = np.mean(all_counts, axis=0)


print("mean_counts: ", mean_counts)

min_counts = np.min(all_counts, axis=0)
max_counts = np.max(all_counts, axis=0)

print("max_counts: ", max_counts)
print("min_counts: ", min_counts)

print("Concat comms: ", all_concats)

# Sample numbers
samples = [50,100,500,1000,2000,5000,10000,50000,100000,180000]
concat_samples = [250000,  500000, 750000, 1000000]

# Plot
plt.figure(figsize=(8, 5))
plt.plot(
	samples,
	mean_counts[3:],
	color="#1f77b4",
	linewidth=2,
	label="Mean",
	marker="o"
	)

plt.fill_between(
	samples,
	min_counts[3:],
	max_counts[3:],
	color="#2A9D8F",
	alpha=0.3,
	label="Range"
	)

plt.plot(
	concat_samples,
	all_concats,
	color="#1f77b4",
	linewidth=2,
	label="Concats",
	marker="o"
	)

plt.xscale("log") # optional since samples span several orders of magnitude

plt.rcParams.update({
	"font.size": 12,
	"axes.labelsize": 14,
	"axes.titlesize": 15,
	"legend.fontsize": 11,
	"xtick.labelsize": 11,
	"ytick.labelsize": 11
	})
plt.xlabel("Number of Samples")
plt.ylabel("Number of Communities")
plt.title("Community Count Across Healthy Controls")
plt.grid(
    True,
    which="major",
    linestyle="--",
    alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("comm_analysis_w_concat.pdf", dpi=300)
plt.show()
