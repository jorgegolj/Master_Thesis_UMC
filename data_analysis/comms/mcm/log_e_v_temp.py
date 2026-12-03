import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

csv_files = [
    "/scratch/users/P103630/data/pp/HC/comms/windows/002/annealing/180/HC_002_block_000_180_sec_log_e.csv",
    "/scratch/users/P103630/data/pp/HC/comms/windows/002/annealing/060/HC_002_block_000_60_sec_log_e.csv",
    "/scratch/users/P103630/data/pp/HC/comms/windows/002/annealing/030/HC_002_block_000_30_sec_log_e.csv",
    #"/scratch/users/P103630/data/pp/HC/comms/windows/002/parallel_tempering/015/HC_002_block_000_15_sec_log_e.csv",
    #"/scratch/users/P103630/data/pp/HC/comms/windows/002/parallel_tempering/015/HC_002_block_005_15_sec_log_e.csv",
]

labels = [
    "180",
    "60",
    "30",
    #"pt: 15 sec (block 000)",
    #"pt: 15 sec (block 005)"
]

sample_sizes = [180000,60000, 30000]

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
    mask = df["temperature"] < 1000

    temperature = df.loc[mask, "temperature"].to_numpy()
    log_e = df.loc[mask, "log_e"].to_numpy()

    #temperature = df["temperature"].values
    #log_e = df["log_e"].values
    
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

