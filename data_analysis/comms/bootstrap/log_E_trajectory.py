import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

subject=4
samples=1000

# Path to your CSV file
csv_file = Path(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/comms/bootstrap/{subject:03d}/HC004_N01000_c_100_exp_3_log_e.csv")

# Load CSV
df = pd.read_csv(csv_file)

# Extract first column (log_e)
log_e = df["log_e"].values

print("min: ", np.min(log_e))
print("max: ", np.max(log_e))


# Iteration numbers
iterations = range(len(log_e))

# Plot
plt.figure(figsize=(8, 5))

plt.plot(
    iterations,
    -log_e,
    color="#2A9D8F",
    linewidth=1.5,
)

plt.xlabel("Iteration")
plt.ylabel("log(E)")
plt.title("Annealing Trajectory")

plt.yscale("log")

plt.grid(
    True,
    linestyle="--",
    alpha=0.3
)

ax = plt.gca()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(f"annealing_trajectory_{subject:03d}_c_100_exp_3_log_e.csv.pdf", format="pdf")
plt.show()
