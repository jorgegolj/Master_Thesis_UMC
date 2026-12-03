import numpy as np
import matplotlib.pyplot as plt

subject = 2
window = 0
ROI = 200

x = np.load(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/binarised/mag/bin_210_theta_180_HC_{subject:03d}.npy"
)

x_n = np.load(
    f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/binarised/norm/bin_210_theta_180_HC_{subject:03d}_norm.npy"
)

if x.all() == x_n.all():
	print("equal")
# Extract one window and one ROI
signal = x[window, :, ROI]
signal_n = x_n[window, :, ROI]

if signal.all() == signal_n.all():
	print("equal")


fig, ax = plt.subplots(
    1, 2,
    figsize=(14, 4),
    sharey=True
)

# Magnitude binarization
ax[0].step(
    np.arange(len(signal)),
    signal,
    where="mid"
)
ax[0].set_title("Magnitude-based binarization")
ax[0].set_xlabel("Sample")
ax[0].set_ylabel("Binary value")
ax[0].set_ylim(-0.1, 1.1)
ax[0].grid(True)

# Normalized binarization
ax[1].step(
    np.arange(len(signal_n)),
    signal_n,
    where="mid"
)
ax[1].set_title("Normalized binarization")
ax[1].set_xlabel("Sample")
ax[1].set_ylim(-0.1, 1.1)
ax[1].grid(True)

plt.suptitle(
    f"Subject {subject:03d} | Window {window} | ROI {ROI}"
)

plt.savefig(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/plots/amp_vs_norm_bin_ts_{subject:03d}.pdf", format="pdf")

plt.tight_layout()
plt.show()
