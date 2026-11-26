import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

HC_subjects = [2, 3, 4, 5, 6, 8, 9, 10]
glio_subjects = [1, 2, 3, 4 , 5, 6, 7, 8, 9, 10]

#HC intrasubject
HC_vals = []
HC_means = []
for sub in HC_subjects:
    df = pd.read_csv(f"/scratch/users/P103630/plots/NMI/HC/HC_self_{sub:03d}_15_sec_nmi.csv")
    df_vals = df.to_numpy().flatten()
    HC_vals.append(df_vals)
    HC_means.append(np.mean(df))
mean_intra_HC = np.mean(HC_means)

#Intersubject HC
df1 = np.loadtxt(f"/scratch/users/P103630/plots/NMI/HC/intersub_HC_15_sec_nmi_mean.csv", delimiter=",")
df1_val = df1[np.triu_indices_from(df1, k=0)]
mean_inter_HC = np.mean(df1_val)

#glioma intrasubject
glio_vals = []
glio_means = []
for sub in glio_subjects:
    df = pd.read_csv(f"/scratch/users/P103630/plots/NMI/glioma/glio_self_{sub:04d}_15_sec_nmi.csv")
    df_vals = df.to_numpy().flatten()
    glio_vals.append(df_vals)
    glio_means.append(np.mean(df))
mean_intra_glio = np.mean(glio_means)

#Intersubject glioma
df2 = np.loadtxt(f"/scratch/users/P103630/plots/NMI/glioma/intersub_glio_15_sec_nmi_mean.csv", delimiter=",")
df2_val = df2[np.triu_indices_from(df2, k=0)]
mean_inter_glio = np.mean(df2_val)

#Intersubject HC vs. glioma
df3 = pd.read_csv(f"/scratch/users/P103630/plots/NMI/intersub_HCvGlio_15_sec_nmi_mean.csv")
df3_val = df3.to_numpy().flatten()
mean_inter_HC_glio = np.mean(df3_val)


plt.hist(HC_vals, alpha=0.5, color="cyan", label="Intrasub HC")
plt.axvline(mean_intra_HC, linestyle="--", color="aqua", label="Mean Intrasub HC")
#plt.hist(HC_means, alpha=0.5, color="orange", label="Intrasub HC Means")

#plt.hist(df1_val, alpha=0.5, color="b", label="Intersub HC")
#plt.axvline(mean_inter_HC, linestyle="--", color="royalblue", label="Mean Intersub HC")


plt.hist(glio_vals, alpha=0.5, color="grey", label="Intrasub Glioma")
plt.axvline(mean_intra_glio, linestyle="--", color="r", label="Mean Intrasub Glioma")
#plt.hist(glio_means, alpha=0.5, color="yellow", label="Intrasub Glioma Means")

#plt.hist(df2_val, alpha=0.5, color="r", label="Intersub Glioma")
#plt.axvline(mean_inter_glio, linestyle="--", color="pink", label="Mean Intersub Glioma")



#plt.hist(df3_val, alpha=0.5, color="g", label="Intersub HC vs Glioma")
#plt.axvline(mean_inter_HC_glio, linestyle="--", color="palegreen", label="Mean Intersub HC vs Glioma")


#plt.yscale("log")

plt.title(f"Intrasubject NMI")
plt.xlabel("Normalised Mutual Information")
plt.ylabel("Frequency")
plt.legend()
plt.savefig(f"/scratch/users/P103630/plots/NMI/intrasub_hist.pdf", format="pdf")
plt.show()
