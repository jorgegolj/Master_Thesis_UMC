import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

subjects = [2,3,4,5,6,8,9,10]

sample_size = 50000


data_dir = Path("/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/comms/bootstrap/")

fig, ax = plt.subplots(figsize=(10,6))

for subject in subjects:

    sub_idx = f"{subject:03d}"
    sub_dir = data_dir / sub_idx

    # find file corresponding to chosen sample size
    files = list(sub_dir.glob(f"*{sample_size}.csv"))

    if len(files) == 0:
        print(
            f"No file found for subject {subject:03d} "
            f"and sample size {sample_size}"
        )
        continue

    csv_file = files[0]

    df = pd.read_csv(csv_file)

    log_e = df["log_e"].values

    iterations = np.arange(len(log_e))

    ax.plot(
        iterations,
        -log_e,
        alpha=0.7,
        linewidth=1.5,
        label=f"{subject:03d}"
    )

    print(
        f"Subject {subject:03d}: "
        f"min={np.min(log_e):.3f}, "
        f"max={np.max(log_e):.3f}"
    )

# -----------------------------------------

ax.set_yscale("log")

ax.set_xlabel("Iteration")
ax.set_ylabel("-log(E)")
ax.set_title(
    f"Annealing Trajectories ({sample_size} samples)"
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    True,
    linestyle="--",
    alpha=0.3
)

ax.legend(
    title="Subject",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()
plt.show()
