import h5py
import numpy as np
import matplotlib.pyplot as plt

with h5py.File("/net/beegfs/users/P103630/data/pp/HC/comms/windows/HC_002_log_e_inter_wind_summary.h5", "r") as f:
    run_log_e = f["sub_002/run_log_e"][:]
    window_sizes = f["sub_002/window_sizes"][:]

mean_winds = np.mean(run_log_e, axis=1)

fig, ax = plt.subplots(figsize=(10,10), layout='constrained')

ax.plot(window_sizes, mean_winds, marker='x', ms=10)

for w, logs in zip(window_sizes, run_log_e):
	
	jitterx = np.random.normal(0, 5, len(logs))
	
	ax.scatter(
		w + jitterx,
        logs,
        alpha=0.3,
        s=10,
        color="#2A9D8F"
		)

plt.xlabel("Window Size (sec)")
plt.ylabel("-Log E")
plt.title("Log Evidence Across Window Sizes (HC = 002)")
plt.savefig("/scratch/users/P103630/plots/mcm/HC_002_log_e_inter_window.pdf", format="pdf")
plt.show()