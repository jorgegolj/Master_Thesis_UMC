from pathlib import Path
import numpy as np

subjects = [2,3,4,5,6,8,9,10]

#sample_sizes = [ 1, 5, 10, 50, 100, 500, 1000, 2000, 5000, 10000]
sample_sizes = [150000]


# Load all datasets
data = [
    np.load(
        f"/home/P103630/data/pp/HC/binarised/blocks/005/bin_210_theta_180_HC_{subject:03d}_norm.npy"
    )
    for subject in subjects
]

for subject, subject_data in zip(subjects, data):

    n_epochs, n_samples, n_rois = subject_data.shape

    print(
        f"\nProcessing subject {subject:03d}"
    )

    output_dir = Path(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/binarised/bootstrap/{subject:03d}")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    total_available = n_epochs * n_samples

    print(
        f"Available sequences = {total_available}"
    )

    for N in sample_sizes:

        if N > total_available:
            print(
                f"Skipping N={N} "
                "(not enough samples)"
            )
            continue

        outfile = (
            output_dir
            / f"HC{subject:03d}_N{N:05d}.dat"
        )

        written = 0

        with open(outfile, "w") as f:

            for epoch in range(n_epochs):

                for sample in range(n_samples):

                    if written >= N:
                        break

                    row = subject_data[
                        epoch,
                        sample
                    ]

                    state_string = "".join(
                        row.astype(np.uint8)
                           .astype(str)
                    )

                    f.write(
                        state_string + "\n"
                    )

                    written += 1

                if written >= N:
                    break

        print(
            f"Created {outfile.name} "
            f"with {written} sequences"
        )

print("\nDone.")


