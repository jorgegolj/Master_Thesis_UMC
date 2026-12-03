import numpy as np

subjects = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Load all datasets
data = [
    np.load(f"/scratch/users/P103630/data/pp/glioma/cortical/210_theta_180_glioma_{subject:04d}.npy")
    for subject in subjects
]

# Store normalized datasets
data_pct = []

for arr in data:

    # Compute min and max along sample axis
    mins = arr.min(axis=1, keepdims=True)
    maxs = arr.max(axis=1, keepdims=True)

    # Avoid division by zero
    ranges = maxs - mins
    ranges[ranges == 0] = 1

    # Min-max normalization to [0, 100]
    normalized = 100 * (arr - mins) / ranges

    data_pct.append(normalized)

print("Number of datasets:", len(data_pct))
print("Shape of first normalized dataset:", data_pct[0].shape)

for subject, normalized in zip(subjects, data_pct):
    np.save(
        f"/scratch/users/P103630/data/pp/glioma/normalised/210_theta_180_glioma_{subject:04d}_norm.npy",
        normalized
    )
