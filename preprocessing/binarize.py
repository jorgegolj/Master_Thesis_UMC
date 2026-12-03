import numpy as np

subjects = [2, 3, 4, 5, 6, 8, 9, 10]

block_sizes = [5]

data = [
    np.load(
        f"/scratch/users/P103630/data/pp/HC/normalised/210_theta_180_HC_{subject:03d}_norm.npy"
    )
    for subject in subjects
]


def binarize_by_block(arr, block_size):

    n_windows, n_samples, n_rois = arr.shape

    binary_arr = np.zeros(
        arr.shape,
        dtype=np.uint8
    )

    for start in range(
        0,
        n_windows,
        block_size
    ):

        end = min(
            start + block_size,
            n_windows
        )

        block = arr[start:end]

        median = np.median(
            block,
            axis=(0, 1),
            keepdims=True
        )

        binary_arr[start:end] = (
            block > median
        ).astype(np.uint8)

    return binary_arr


for subject, arr in zip(subjects, data):

    for block_size in block_sizes:

        binary_x = binarize_by_block(arr, block_size)

        print(f"Subject {subject:03d} for {block_size} sec: ", binary_x.shape)

        np.save(f"/scratch/users/P103630/data/pp/HC/binarised/windows/{subject:03d}/{block_size:03d}/{block_size}_sec_bin_210_theta_180_glioma_{subject:04d}_norm.npy", binary_x)