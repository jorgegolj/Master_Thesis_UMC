import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

subjects = [3,4,5,6,8,9,10]

# Directory of bootstrap samples
data_dir = Path(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/comms/bootstrap")

all_logs = []

for subject in subjects:

	sub_idx = f"{subject:03d}"
	
	sub_dir = data_dir / sub_idx

	files = sorted(sub_dir.glob("*.ron"))

	logs_sub = []

	for file_path in files:

		with open(file_path, "r") as f:
			text = f.read()
		
		log_e = re.findall(
			r'log_e:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)',
			text
			)

		logs_sub.extend([float(x) for x in log_e])
	
	# Store logs for this subject
	all_logs.append(logs_sub)

print(len(all_logs))


#Concatenated sample sets 

concat_dir = data_dir / "concat"

files_concat = sorted(concat_dir.glob("*.ron"))

logs_concat = []

for file_path in files_concat:

		with open(file_path, "r") as f:
			text = f.read()
		
		log_e = re.findall(
			r'log_e:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)',
			text
			)

		logs_concat.extend([float(x) for x in log_e])


logs_concat = np.array(logs_concat)
print(logs_concat.shape)

# Shape: (n_subjects, n_samples_sizes)
all_logs = np.array(all_logs)

print(all_logs.shape)
print(all_logs)

mean_logs = np.mean(all_logs, axis=0)
min_logs = np.min(all_logs, axis=0)
max_logs = np.max(all_logs, axis=0)

# Sample numbers
samples = np.array([1,5,10,50,100,500,1000,2000,5000,10000,50000,100000,180000])
samples_concat = np.array([250000,750000,500000,1000000])

#bits per sample
bps= (-all_logs / np.log(2)) / samples

#print(bps)

mean_bps = np.mean(bps, axis=0)
min_bps = np.min(bps, axis=0)
max_bps = np.max(bps, axis=0)

print("Mean Bits per Sample: ", mean_bps)
print("Min Bits per Sample:", min_bps)
print("Max Bits per Sample:", max_bps)


# Plot
plt.figure(figsize=(8, 5))
plt.plot(
	samples,
	mean_logs,
	color="#1f77b4",
	linewidth=2,
	label="Mean",
	marker="o"
	)

plt.fill_between(
	samples,
	min_logs,
	max_logs,
	color="#2A9D8F",
	alpha=0.3,
	label="Range"
	)

plt.plot(samples_concat,
	logs_concat,
	color="#1f77b4",
	linewidth=2,
	label="Concat",
	marker="o")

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
plt.ylabel("Bits per Sample")
plt.title("Bits per Sample Across Sample Set Sizes (HC)")
plt.grid(
    True,
    which="major",
    linestyle="--",
    alpha=0.3)
plt.legend()
plt.tight_layout()

#plt.savefig("compress_analysis_HC.pdf", dpi=300)
plt.show()

