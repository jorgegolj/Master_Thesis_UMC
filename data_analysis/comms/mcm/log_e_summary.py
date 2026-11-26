import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import h5py

subjects = [11, 12]                    # Subject idx
window_sizes = [15]                     # Duration of window (sec) used for binarisation and MCM extraction
clust = 17                      # Number of communities for hierarchical clustering (based on mean ICCs per window size)
n_rois = 210                    # Number of ROIs
group = "HC"                # HC or glioma
algorithm = "adaptive_annealing"        #annealing or adaptive_annealing or parallel_tempering 



# Load log_e files
parent_dir = Path(f"/scratch/users/P103630/data/pp/")


#Output data file 
outfile = (parent_dir / group / "comms" / "windows" /  f"{group}_log_e_data_summary.h5")

with h5py.File(outfile, "a") as f:

    for subject in subjects:

        all_log_e_subject = []

        # Indexing format
        if group == "glioma":
            sub_idx = f"{subject:04d}"
        elif group == "HC":
            sub_idx = f"{subject:03d}"

         # Store data in outfile
        subject_name = f"sub_{sub_idx}"

        # Delete old entries if rerunning
        if subject_name in f:
            del f[subject_name]

        subject_group = f.require_group(subject_name)
        run_group = subject_group.require_group("run_log_e")

        subject_group.create_dataset("window_sizes", data=np.array(window_sizes))
        subject_group.attrs["subject"] = sub_idx

        for wind in window_sizes:

            # Count all log_e files
            data_dir = (parent_dir / group / "comms" / "windows" / sub_idx / algorithm /  f"{wind:03d}")
            files = sorted(data_dir.glob("*.csv"))
            run_idx = range(len(files))

            #Record the best log e in each run
            log_e_wind = []

            for i in run_idx:

                data_file = (data_dir / f"{group}_{sub_idx}_block_{i:03d}_{wind}_sec_log_e.csv")

                #print(data_file)

                df = pd.read_csv(data_file, on_bad_lines='skip')

                log_e = df["log_e"].values

                best_log_e = log_e[-1]

                log_e_wind.append(best_log_e)
            
            window_name = f"{wind:03d}"
            window_group = run_group.require_group(window_name)

            # Delete old window entries if rerunning
            if "data" in window_group:
                del window_group["data"]

            window_group.create_dataset("data", data=np.array(log_e_wind))
            window_group.attrs["window"] = wind


