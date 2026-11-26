from pathlib import Path
import numpy as np


concat_spec = [
	(2, 150000),
	(3, 150000),
	(4, 150000),
	(5, 150000),
	(8, 150000),
	(9, 150000),
	(10, 100000)
	
]

# -------------------------
# Output file
# -------------------------
outfile = Path(
    "/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/binarised/bootstrap/concat_234589_150k_10_100k.dat"
)

total_written = 0

with open(outfile, "w") as f:

	for subject, N in concat_spec:

		print(f"Loading subject {subject:03d}")

		subject_data = np.load(f"norm/bin_210_theta_180_HC_{subject:03d}_norm.npy")

		n_epochs, n_samples, n_rois = subject_data.shape

		# Flatten epochs and samples into one sequence	
		flat_data = subject_data.reshape(n_epochs * n_samples, n_rois)
		
		available = flat_data.shape[0]


		if N > available:
			raise ValueError(
				f"Subject {subject:03d}: requested {N} samples "
				f"but only {available} available.")

		print(f"Taking {N} samples from subject {subject:03d}")

		#Random selection of datapoints from N samples
		idx = np.random.choice(
			available,
			size=N,
			replace=False
			)

		for row in flat_data[idx]:

			state_string = "".join(
				row.astype(np.uint8).astype(str))

			f.write(state_string + "\n")

			total_written += 1

print(
    f"\nCreated {outfile}"
)
print(
    f"Total samples written: {total_written}"
)
