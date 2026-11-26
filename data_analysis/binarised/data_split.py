from pathlib import Path
import numpy as np

subjects = [2, 3, 4, 5, 6, 8, 9, 10]

# Load all datasets
data = [
    np.load(
        f"norm/bin_210_theta_180_HC_{subject:03d}_norm.npy"
    )
    for subject in subjects
]

# Check dimensions
n_epochs, n_samples, n_rois = data[0].shape

print(f"epochs  = {n_epochs}")
print(f"samples = {n_samples}")
print(f"ROIs    = {n_rois}")

# Process each subject separately
for subject, subject_data in zip(subjects, data):

    # Create directory for this subject
    output_dir = Path(f"{subject:03d}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing subject {subject:03d}")

    # Create one .dat file per epoch
    for epoch in range(n_epochs):

        outfile = output_dir / f"HC{subject:03d}_epoch{epoch:03d}.dat"

        with open(outfile, "w") as f:

            # Iterate through all samples in the epoch
            for sample in range(n_samples):

                # Shape: (210,)
                row = subject_data[epoch, sample]

                # Convert binary vector to string
                state_string = "".join(
                    row.astype(np.uint8).astype(str)
                )

                f.write(state_string + "\n")

    print(
        f"Created {n_epochs} datasets in folder {subject:03d}"
    )

print("\nDone.")
