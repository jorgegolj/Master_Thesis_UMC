import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re

block_size = 15
subjects = [1, 2, 3, 4, 5]

n_rois = 210

# Directory of block samples
data_dir = Path(f"/scratch/users/P103630/data/pp/glioma/comms/windows/")

fig = plt.figure(figsize=(15,10))

# 2 rows, 6 columns
gs = fig.add_gridspec(
    2, 
    6,
    wspace=0.8, # horizontal spacing
    #hspace=0.35 # vertical spacing  
    )

# Top row: 3 equally spaced plots
ax1 = fig.add_subplot(gs[0, 0:2]) 
ax2 = fig.add_subplot(gs[0, 2:4]) 
ax3 = fig.add_subplot(gs[0, 4:6]) 
#ax4 = fig.add_subplot(gs[0, 6:8]) 
#ax5 = fig.add_subplot(gs[0, 8:10]) 

# Bottom row: centered
ax4 = fig.add_subplot(gs[1, 0:2]) 
ax5 = fig.add_subplot(gs[1, 2:4]) 
ax6 = fig.add_subplot(gs[1, 4:6])
#ax9 = fig.add_subplot(gs[1, 6:8])
#ax10 = fig.add_subplot(gs[1, 8:10]) 

axes = [ax1, ax2, ax3, ax4, ax5, ax6]


for i, (consensus, subject) in enumerate(zip(all_consensus, subjects)):

    im = axes[i].imshow(
        consensus,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    axes[i].set_title(
        f"Subject = {subject}"
    )

    axes[i].set_xlabel("ROI")

    if i == 0:
        axes[i].set_ylabel("ROI")

    if i == 5:
        axes[i].set_ylabel("ROI")

cbar = fig.colorbar(im, ax=axes, shrink=0.7)
cbar.set_label("Fraction of runs in same ICC")
plt.suptitle("Consensus Matrices Across Healthy Controls", fontsize=16)
plt.savefig(f"/scratch/users/P103630/plots/consensus_mat/HC_consensus_mat 15_lr.png", format="png")
#plt.tight_layout()
plt.show()


