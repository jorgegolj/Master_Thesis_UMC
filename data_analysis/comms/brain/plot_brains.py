from nilearn import plotting
import matplotlib.pyplot as plt

files = [
    "/scratch/users/P103630/plots/brain/community_map_hiera_5_HC002_block035_5_sec_result.nii.gz",
    "/scratch/users/P103630/plots/brain/community_map_hiera_10_HC002_block017_10_sec_result.nii.gz",
    "/scratch/users/P103630/plots/brain/community_map_hiera_15_HC002_block011_15_sec_result.nii.gz",
    "/scratch/users/P103630/plots/brain/community_map_hiera_30_HC002_block005_30_sec_result.nii.gz",
    "/scratch/users/P103630/plots/brain/community_map_hiera_60_HC002_block002_60_sec_result.nii.gz"
]

titles = [
    "Block 5",
    "Block 10",
    "Block 15",
    "Block 30",
    "Block 60"
]

# Plot

fig = plt.figure(figsize=(15,10))

# 2 rows, 6 columns
gs = fig.add_gridspec(
    2, 
    6,
    wspace=0.5, # horizontal spacing
    #hspace=0.35 # vertical spacing  
    )

# Top row: 3 equally spaced plots
ax1 = fig.add_subplot(gs[0, 0:2]) # block 5
ax2 = fig.add_subplot(gs[0, 2:4]) # block 10
ax3 = fig.add_subplot(gs[0, 4:6]) # block 15

# Bottom row: centered
ax4 = fig.add_subplot(gs[1, 1:3]) # block 30
ax5 = fig.add_subplot(gs[1, 3:5]) # block 60

axes = [ax1, ax2, ax3, ax4, ax5]


for i, (file, title) in enumerate(zip(files, titles)):

    plotting.plot_roi(
        file,
        axes=axes[i],
        title=title,
        draw_cross=False,
        colorbar=False
    )

# remove unused last panel
axes[-1].axis("off")

plt.savefig("/scratch/users/P103630/plots/brain/hierarchical_clustering_brain.pdf", format="pdf")

#plt.tight_layout()
plt.show()