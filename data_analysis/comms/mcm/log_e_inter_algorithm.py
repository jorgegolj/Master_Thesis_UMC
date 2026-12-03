from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

subject = 2                    # Subject idx
wind = 15                    # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
group = "HC"                # HC or glioma
#algorithm = "adaptive_annealing"        #annealing or adaptive_annealing or parallel_tempering 

# Indexing format
if group == "glioma":
    sub_idx = f"{subject:04d}"
elif group == "HC":
    sub_idx = f"{subject:03d}"

# Load log_e files
parent_dir = Path(f"/scratch/users/P103630/data/pp/")


# Replace these with your actual algorithm directory names
#algorithms = ["annealing", "adaptive_annealing", "parallel_tempering"]
params = [  
    "local_1M1k10k10u10u", 
    "local_1M1k10u10u", 
    "local_100k1k10u10u",
    "local_10k1k100n10u",
    "local_1k100100n10u",
    "local_10010100n10u"
    ]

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
"""
for algorithm in algorithms:
    data_dir = (
        parent_dir / group / "comms" / "windows"
        / sub_idx / "sa_greedy" / f"{wind:03d}" / param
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
            "params": param,
            #"algorithm": algorithm,
            "run_id": run_id,
            "run_order": run_order,
            "file": file_path.name,
            **metrics,
        })
"""
base_dir = (
    parent_dir / group / "comms" / "windows"
    / sub_idx / "sa_greedy" / f"{wind:03d}"
)

if base_dir.is_dir():
    local_dirs = sorted(
        path for path in base_dir.iterdir()
        if path.is_dir() and path.name.startswith("local")
    )

    for param_dir in local_dirs:
        files = sorted(
            path for path in param_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".ron"
        )

        for run_order, file_path in enumerate(files):
            metrics = extract_metrics(file_path)

            # Use a block number from the filename if present; otherwise use its stem.
            match = re.search(r"_block_(\d+)(?:_|\.|$)", file_path.name)
            run_id = match.group(1) if match else file_path.stem

            records.append({
                "params": param_dir.name,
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
    results.groupby("params")[["log_e", "n_communities", "time_seconds"]]
    .agg(["count", "mean", "median", "std"])
)
print("\nSummary by parameters:")
print(summary)

summary_path = base_dir / "summary_params.csv"
summary.to_csv(summary_path)

# Visual comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, metric, title in zip(
    axes,
    ["log_e", "n_communities", "time_seconds"],
    ["Log evidence", "Number of communities", "Time (seconds)"],
):
    
    values = [
        results.loc[results["params"] == param, metric].dropna()
        for param in params
    ]
    """
    values = [
        results.loc[results["algorithm"] == algorithm, metric].dropna()
        for algorithm in algorithms

    ]
    """
    ax.boxplot(values, tick_labels=params)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig(f"/scratch/users/P103630/plots/mcm/params_greedy_sa_comparison.png", format="png")
plt.show()