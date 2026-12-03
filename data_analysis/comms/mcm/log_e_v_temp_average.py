import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

subject = 2                    # Subject idx
wind = 15                    # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
group = "HC"                # HC or glioma

# Indexing format
if group == "glioma":
    sub_idx = f"{subject:04d}"
elif group == "HC":
    sub_idx = f"{subject:03d}"

parent_dir = Path(f"/scratch/users/P103630/data/pp")


# Matches numeric values, including negative values and scientific notation
number_pattern = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

def extract_metrics(file_path):
    text = file_path.read_text()

    log_match = re.search(rf"\blog_e\s*:\s*({number_pattern})", text)
    time_match = re.search(rf"\btime_seconds\s*:\s*({number_pattern})", text)

    # Each bits string represents one community in the supplied file format
    communities = re.findall(r'\bbits\s*:\s*"([01]+)"', text)

    if not log_match:
        raise ValueError(f"Could not find log_e in {file_path}")
    if not time_match:
        raise ValueError(f"Could not find time_seconds in {file_path}")

    return {
        "log_e": float(log_match.group(1)),
        "n_communities": len(communities),
        "time_seconds": float(time_match.group(1)),
    }

base_dir = (
    parent_dir / group / "comms" / "windows"
    / sub_idx / "sa_greedy" / f"{wind:03d}"
)

data_dirs = sorted(
    path for path in base_dir.iterdir()
    if path.is_dir() and path.name.startswith(("exp"))
)

plt.figure(figsize=(8, 5))
averages = {}

for folder in data_dirs:
    file_means = []

    # rglob also finds CSVs in subfolders of this folder.
    csv_files = sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() == ".csv"
    )

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        df.columns = df.columns.str.strip()

        required_columns = {"temperature", "log_e"}
        if not required_columns.issubset(df.columns):
            raise ValueError(
                f"{csv_file} must contain columns named "
                f"'temperature' and 'log_e'; found {list(df.columns)}"
            )

        values = df[["temperature", "log_e"]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        # Average within each file first, so each file contributes equally
        # at each temperature.
        file_means.append(
            values.groupby("temperature", as_index=False)["log_e"].mean()
        )

    if not file_means:
        print(f"No CSV files found in {folder}")
        continue

    folder_data = pd.concat(file_means, ignore_index=True)
    average = (
        folder_data.groupby("temperature", as_index=False)["log_e"]
        .mean()
        .sort_values("temperature")
    )

    averages[folder.name] = average

    plt.plot(
        average["temperature"],
        average["log_e"],
        label=folder.name,
    )

plt.xlabel("Temperature")
plt.ylabel("Average log_e")
plt.title("Average log_e vs Temperature")
plt.legend()
plt.tight_layout()
plt.show()

