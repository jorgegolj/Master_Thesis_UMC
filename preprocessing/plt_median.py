import numpy as np
import matplotlib.pyplot as plt

subject=2
window=0
ROI=200
norm=True

x = np.load(f"/scratch/users/P103630/data/pp/HC/normalised/210_theta_180_HC_{subject:03d}_norm.npy")

# First window, first ROI
signal = x[:, :, ROI]

#Median of this signal
median = np.median(signal)

plt.figure(figsize=(10, 4))
plt.plot(signal)
plt.axhline(y=median, color="red", linestyle=":",linewidth=2,label=f"Median = {median:.3f}")
plt.xlabel("Sample")
if norm == True:
	plt.ylabel("Relative Amplitude")
else:
	plt.ylabel("Amplitude")
plt.title(f"Window {window}, ROI {ROI}")
plt.grid(True)
#plt.savefig(f"/data/anw/anw-work/MULTINET/jgonzaleslarragoiti/data/pp/HC/plots/median_prep_sub{subject:03d}_win{window}_ROI{ROI}.pdf", format="pdf")
plt.show()
