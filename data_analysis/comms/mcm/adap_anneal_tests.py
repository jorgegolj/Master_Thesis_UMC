from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

subject = 2                    # Subject idx
wind = 15                    # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
group = "HC"                # HC or glioma
algorithm = "adaptive_annealing"        #annealing or adaptive_annealing or parallel_tempering 
tests = [0, 1, 2, 3, 4, 5]


# Indexing format
if group == "glioma":
    sub_idx = f"{subject:04d}"
elif group == "HC":
    sub_idx = f"{subject:03d}"

# Load log_e files
parent_dir = Path(f"/scratch/users/P103630/data/pp/")

# Replace these with your actual algorithm directory names
#algorithms = ["annealing", "adaptive_annealing", "parallel_tempering"]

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

records = []

for test_idx in tests:
    data_dir = (
        parent_dir / group / "comms" / "windows"
        / sub_idx / algorithm / "test" / f"{test_idx:03d}"   
        )

    files = sorted(
        path for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".ron"
    )

    for run_order, file_path in enumerate(files):
        metrics = extract_metrics(file_path)

        # Use a block number from the filename if present; otherwise use its stem.
        match = re.search(r"_block_(\d+)(?:_|\.|$)", file_path.name)
        run_id = match.group(1) if match else file_path.stem

        records.append({
            "test index": test_idx,
            "run_id": run_id,
            "run_order": run_order,
            "file": file_path.name,
            **metrics,
        })

results = pd.DataFrame(records)

if results.empty:
    raise FileNotFoundError("No .ron files were found in the algorithm directories.")

print(results.to_string(index=False))

# Compare the distribution of each metric across algorithms
summary = (
    results.groupby("test index")[["log_e", "n_communities", "time_seconds"]]
    .agg(["count", "mean", "median", "std"])
)
print("\nSummary by test index:")
print(summary)

# Visual comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, metric, title in zip(
    axes,
    ["log_e", "n_communities", "time_seconds"],
    ["Log evidence", "Number of communities", "Time (seconds)"],
):
    values = [
        results.loc[results["test index"] == test_idx, metric].dropna()
        for test_idx in tests
    ]
    ax.boxplot(values, tick_labels=tests)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.show()