import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Folder containing all .ron files
data_dir = Path(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/comms/bootstrap/010/")

files = sorted(data_dir.glob("*.ron"))

n_communities = []

for file_path in files:

    with open(file_path, "r") as f:
        text = f.read()

    communities = re.findall(r'bits:\s*"([01]+)"', text)

    n_communities.append(len(communities))

# Sample numbers
samples = [1,5,10,50,100,500,1000,2000,5000,10000,50000,100000,180000]

plt.figure(figsize=(10,5))
plt.plot(samples, n_communities, marker='o')
plt.xlabel("Samples")
plt.ylabel("Number of communities")
plt.title("Communities per # Samples")
plt.grid(True)
plt.savefig(f"010_comm_analysis")
plt.tight_layout()
plt.show()
