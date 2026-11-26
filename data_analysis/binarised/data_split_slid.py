from pathlib import Path
import numpy as np


basis_size = 5   #Unit of binarisation procedure
blocks = 36 #Number of datasets generated
subjects = [13,14] #Subject idx
window_sizes = [15]   #Window size (sec) for data splitting
group = "HC"        #HC or glioma
parent_dir = Path(f"/scratch/users/P103630/data/pp/{group}/binarised") #Data path


for window_size in window_sizes:

    for subject in subjects:

        # Indexing format
        if group == "glioma":
            sub_idx = f"{subject:04d}"
        elif group == "HC":
            sub_idx = f"{subject:03d}"

        #Load data file
        data_dir = parent_dir / "pre_split" / f"{basis_size}_sec" 
        data_file = data_dir / f"{basis_size}_sec_bin_210_theta_180_{group}_{sub_idx}_norm.npy"
        subject_data = np.load(data_file)

        n_epochs, n_samples, n_rois = (subject_data.shape)

        print(subject_data.shape)

        output_dir = (parent_dir / "split" / "concat_window_5k_basis" / f"{window_size:03d}" / f"{sub_idx}")
        output_dir.mkdir(parents=True, exist_ok=True)

        n_concats = window_size // 5    #since smallest window size is 5k


        for block in range(blocks):

            possible_starts = np.arange(0, n_epochs, basis_size) 

            chosen_starts = np.random.choice(
                possible_starts,
                size=n_concats,
                replace=False)


            outfile = (output_dir / f"HC_{sub_idx}_block_{block:03d}.dat")

            with open(outfile, "w") as f:

                for start in chosen_starts:

                    for epoch in range(start, start + basis_size):
                        
                        for sample in range(n_samples):

                            row = subject_data[epoch, sample]

                            state_string = "".join(row.astype(np.uint8).astype(str))

                            f.write(state_string + "\n")

            print(f"Created {outfile.name}")