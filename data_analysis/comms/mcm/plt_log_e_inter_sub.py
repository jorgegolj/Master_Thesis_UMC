import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

subjects_HC = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12]                    # Subject idx
subjects_glio = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
window_sizes = [15]                     # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
groups = ["HC", "glioma"]                # HC or glioma

data = []

for group in groups:

    if group == "HC":
        subjects = subjects_HC

    elif group == "glioma":
        subjects = subjects_glio

    with h5py.File(f"/scratch/users/P103630/data/pp/{group}/comms/windows/{group}_log_e_data_summary.h5", "r") as f:

        for subject in subjects:
            
            # Indexing format
            if group == "glioma":
                sub_idx = f"{subject:04d}"
            elif group == "HC":
                sub_idx = f"{subject:03d}"
            
            for wind in window_sizes:
                
                #Extract log evidence values 
                dataset = f[f"sub_{sub_idx}"]["run_log_e"][f"{wind:03d}"]["data"][:]

                #Calculate mean log evidence per window size
                mean_winds = np.mean(dataset)
            
                data.append({
                    "group": group,
                    "subject": sub_idx,
                    "window_size": wind,
                    "mean_log_e": mean_winds,
                    "log_e_vals": dataset})

df = pd.DataFrame(data)

# Select window size
target_window = window_sizes[0]
sub_df = df[df["window_size"] == target_window].copy().reset_index(drop=True)

# Define group colors
group_colors = {
    "HC": "#2A9D8F",      # Teal
    "glioma": "#E76F51"   # Burnt Orange
}

# Order of groups = top -> bottom
group_order = ["HC", "glioma"]

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 10),
    layout="constrained",
    sharey=True          # same y-scale so the groups are directly comparable
)

for ax, group in zip(axes, group_order):
    # Data from each group
    g_df = sub_df[sub_df["group"] == group]
    color = group_colors[group]

    # Subject -> x-position 
    subjects_list = g_df["subject"].unique()
    subject_to_x = {sub: i for i, sub in enumerate(subjects_list)}

    for _, row in g_df.iterrows():
        x_pos = subject_to_x[row["subject"]]
        logs = row["log_e_vals"]
        mean_val = row["mean_log_e"]


        # Random jitter
        jitterx = np.random.normal(0, 0.08, size=len(logs))

        # Individual runs
        ax.scatter(
            x_pos + jitterx,
            logs,
            alpha=0.3,
            s=15,
            color=color,
            edgecolors="none"
        )

        # Mean
        ax.scatter(
            x_pos,
            mean_val,
            marker="X",
            s=80,
            color=color,
            zorder=5
        )
    #Plot mean log E of all subjects 
    group_mean = g_df["mean_log_e"].mean()
    ax.axhline(
        group_mean, 
        linestyle='--',
        color=color,
        alpha=0.3,
        label=f"Group mean of {group}")

    ax.set_xticks(list(subject_to_x.values()))
    ax.set_xticklabels(list(subject_to_x.keys()), rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Log Evidence", fontsize=12)
    ax.set_title(f"{group} (n = {len(subjects_list)})", fontsize=13, color=color)
    ax.legend()
    #ax.grid(True, linestyle="--", alpha=0.4, axis="y")

fig.supxlabel("Subjects", fontsize=12)
fig.suptitle(
    f"Log Evidence Distribution per Subject (Window Size: {target_window}s)",
    fontsize=14
)
plt.savefig(f"/scratch/users/P103630/plots/mcm/log_e_inter_sub.pdf", format="pdf")

plt.show()
