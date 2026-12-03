import numpy as np
import matplotlib.pyplot as plt

subjects = [2,3,4,5,6,8,9,10]

group_sizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 60, 180]

subject_results = {}

for subject in subjects:

    arr = np.load(
        f"/scratch/users/P103630/data/pp/HC/normalised/210_theta_180_HC_{subject:03d}_norm.npy")

    n_windows, n_samples, n_rois = arr.shape

    # Reference
    reference_binary = (arr > np.median(arr, axis=1, keepdims=True)).astype(np.uint8)

    fractions_changed = []

    for group_size in group_sizes:

        # Skip comparison against itself
        if group_size == 1:
            fractions_changed.append(0.0)
            continue

        binary_arr = np.zeros_like(reference_binary)

        for start in range(0, n_windows, group_size):
            end = min(start + group_size, n_windows)

            block = arr[start:end]

            median = np.median(block, axis=(0,1), keepdims=True)

            binary_arr[start:end] = (block > median).astype(np.uint8)

        # Count changed bits
        changed = (binary_arr != reference_binary)

        fraction = changed.mean()

        fractions_changed.append(fraction)

    subject_results[subject] = (fractions_changed)

plt.figure(figsize=(8,5))

for subject in subjects:

    plt.plot(
        group_sizes,
        subject_results[subject],
        marker='o',
        alpha=0.5,
        label=f"{subject:03d}"
        )

mean_curve = np.mean(np.array(list(subject_results.values())), axis=0)

plt.plot(
    group_sizes,
    mean_curve,
    color='black',
    linewidth=3,
    marker='s',
    label='Mean'
)

plt.xlabel("Number of windows used to estimate median")

plt.ylabel("Fraction of bits changed")

plt.title("Sensitivity of binarization to median window size")

plt.grid(True)

plt.legend()

plt.show()

plt.savefig("/scratch/users/P103630/plots/preprocessing/binarise_analysis_w_ full_ts.pdf", format="pdf")