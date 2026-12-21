# -*- coding: utf-8 -*-
"""Fig S3 EN: cluster robustness (silhouette / GMM BIC / cross-method ARI)"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
feats = ["年龄_c", "BMI_c", "HbA1c_c", "lnHOMA_IR", "lnHOMA_B"]
X = StandardScaler().fit_transform(cc[feats])
lab4 = cc["亚型"].values

sil_km, bic_gmm, sil_gmm = {}, {}, {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(X)
    sil_km[k] = silhouette_score(X, km.labels_)
    gm = GaussianMixture(n_components=k, covariance_type="full", n_init=10, random_state=42).fit(X)
    bic_gmm[k] = gm.bic(X)
    sil_gmm[k] = silhouette_score(X, gm.predict(X))

gm4 = GaussianMixture(n_components=4, covariance_type="full", n_init=10, random_state=42).fit(X)
gmm_lab = gm4.predict(X)
hc = AgglomerativeClustering(n_clusters=4, linkage="ward").fit(X)
ari_gmm = adjusted_rand_score(lab4, gmm_lab)
ari_hc = adjusted_rand_score(lab4, hc.labels_)
print(f"GMM ARI={ari_gmm:.3f}, Ward ARI={ari_hc:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
ax = axes[0]
ks = list(sil_km.keys())
ax.plot(ks, [sil_km[k] for k in ks], "o-", color="#084594", label="k-means")
ax.plot(ks, [sil_gmm[k] for k in ks], "s--", color="#cb181d", label="GMM")
ax.axvline(4, color="gray", ls=":", lw=1)
ax.set_xlabel("Number of clusters k"); ax.set_ylabel("Silhouette coefficient")
ax.set_title("A  Silhouette coefficient", fontweight="bold"); ax.legend(frameon=False, fontsize=9)
ax = axes[1]
ax.plot(ks, [bic_gmm[k] for k in ks], "o-", color="#238b45")
ax.axvline(4, color="gray", ls=":", lw=1)
ax.set_xlabel("Number of clusters k"); ax.set_ylabel("BIC (lower is better)")
ax.set_title("B  GMM BIC", fontweight="bold")
ax = axes[2]
mets = ["GMM", "Ward"]
aris = [ari_gmm, ari_hc]
bars = ax.bar(mets, aris, color=["#cb181d", "#756bb1"], width=0.5)
for b, v in zip(bars, aris):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
ax.set_ylim(0, 1); ax.set_ylabel("ARI vs k-means (k = 4)")
ax.set_title("C  Cross-method agreement", fontweight="bold")
for a in axes: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(r"D:\投稿\总院数据库\总院数据库\figS3_cluster_robustness_EN.png", dpi=300, bbox_inches="tight")
print("saved: figS3_cluster_robustness_EN.png")
