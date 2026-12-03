import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import seaborn as sns


subjects = [2,3,4,5,6,8,9,10]

# Directory of bootstrap samples
data_dir = Path(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/comms/bootstrap")

all_logs = []

for subject in subjects:

	sub_idx = f"{subject:03d}"
	
	sub_dir = data_dir / sub_idx

	files = sorted(sub_dir.glob("*1000.ron"))

	subject_logs = []

	for file_path in files:

		with open(file_path, "r") as f:
			text = f.read()

		log_e = re.findall(
			r'log_e:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)',
			text
			)
			
	all_logs.extend([float(x) for x in log_e])

# --------------------------------------------------
# Plot
# --------------------------------------------------


rows = []

for subject, subject_logs in zip(subjects, all_logs):
        rows.append({
            "Subject": str(subject),
            "logE": subject_logs
        })

df = pd.DataFrame(rows)

#mean across all subjects and runs
mean = df["logE"].mean()

plt.figure(figsize=(10,5))

sns.stripplot(
    data=df,
    x="Subject",
    y="logE",
    alpha=1,
    color="steelblue"
)



# Horizontal mean line
plt.axhline(
	mean,
	xmin=0.1,
	xmax=0.9,
	color="crimson",
	linestyle="--",
	linewidth=2.0,
	label=f"Mean = {mean:.2f}"
	)

plt.title("log(E) Distribution by Subject")
plt.tight_layout()
plt.show()
