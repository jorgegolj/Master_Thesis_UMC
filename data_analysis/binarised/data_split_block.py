from pathlib import Path
import numpy as np

subjects = [11] #Subject idx
basis_size = 5   #Unit of binarisation procedure
wind_sizes = [15]   #Window size (sec) for data splitting
group = "HC"        #HC or glioma
parent_dir = Path(f"/scratch/users/P103630/data/pp/{group}/binarised") #Data path

for wind_size in wind_sizes:

    for subject in subjects:

        # Indexing format
        if group == "glioma":
            sub_idx = f"{subject:04d}"
        elif group == "HC":
            sub_idx = f"{subject:03d}"

        #Load data file
        data_file = parent_dir / "pre_split" / f"{basis_size}_sec" / f"{basis_size}_sec_bin_210_theta_180_{group}_{sub_idx}_norm.npy"
        subject_data = np.load(data_file)

        #For current project (180, 1000, 210)
        n_epochs, n_samples, n_rois = (subject_data.shape)

        #Number of 
        blocks = n_epochs // basis_size

        output_dir = (parent_dir / "split" / "concat_window_5k_basis" / f"{wind_size:03d}")
        output_dir.mkdir(parents=True, exist_ok=True)

        for block_idx in range(blocks):

            start_epoch = (block_idx * wind_size)

            end_epoch = (start_epoch + wind_size)

            outfile = (output_dir / f"HC_{subject:03d}_block_{block_idx:03d}.dat")

            with open(outfile, "w") as f:
                for epoch in range(start_epoch,end_epoch):
                    for sample in range(n_samples):
                        row = subject_data[epoch,sample]
                        state_string = "".join(row.astype(np.uint8).astype(str))
                        f.write(state_string + "\n")

            print(f"Created {outfile.name}")