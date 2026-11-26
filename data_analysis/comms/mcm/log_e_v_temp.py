import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

csv_files = [
    "/scratch/users/P103630/data/pp/HC/comms/windows/002/adaptive_annealing/015/HC_002_block_000_15_sec_log_e.csv",
    "/scratch/users/P103630/data/pp/HC/comms/windows/002/adaptive_annealing/015/HC_002_block_005_15_sec_log_e.csv",
    "/scratch/users/P103630/data/pp/HC/comms/windows/002/annealing/015/HC_002_block_000_15_sec_log_e.csv",
    "/scratch/users/P103630/data/pp/HC/comms/windows/002/annealing/015/HC_002_block_005_15_sec_log_e.csv",
    #"/scratch/users/P103630/data/pp/HC/comms/windows/002/parallel_tempering/015/HC_002_block_000_15_sec_log_e.csv",
    #"/scratch/users/P103630/data/pp/HC/comms/windows/002/parallel_tempering/015/HC_002_block_005_15_sec_log_e.csv",
]

labels = [
    "aa: 15 sec (block 000)",
    "aa: 15 sec (block 005)",
    "sa: 15 sec (block 000)",
    "sa: 15 sec (block 005)",
    #"pt: 15 sec (block 000)",
    #"pt: 15 sec (block 005)"
]

sample_sizes = [15000,15000, 15000, 15000]

colors = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7"   # reddish purple
]

plt.figure(figsize=(10, 6))

for i, (file, label) in enumerate(zip(csv_files, labels)):

    df = pd.read_csv(file)

    temperature = df["temperature"].values
    log_e = df["log_e"].values
    
    compres = log_e / sample_sizes[i]

    print(sample_sizes[i])

    plt.plot(
        temperature,
        -compres,
        color=colors[i],
        linewidth=1.5,
        label=label
    )

plt.xlabel("Temperature")
plt.ylabel("-Compressibility")
plt.title("Annealing Trajectories")

plt.xscale("log")
plt.yscale("log")

plt.grid(True, linestyle="--", alpha=0.3)
plt.legend()

ax = plt.gca()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

#plt.savefig("/scratch/users/P103630/plots/mcm/compressiblitiy_v_temp_blocks_norm.png", format="png")

plt.tight_layout()
plt.show()

