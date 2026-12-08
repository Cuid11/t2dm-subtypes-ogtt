# -*- coding: utf-8 -*-
"""第一梯队③聚类稳健性 + 第二梯队④SHAP
稳健性：k=2..6 轮廓系数；GMM BIC；k=3/k=5 敏感性（与k=4交叉表、ARI）；
       GMM(k=4) 与 Ward层次聚类(k=4) 对 k-means 标签的一致性（ARI + 逐类Jaccard）
SHAP：线性模型精确SHAP（coef × 标准化取值），每结局 M0 模型 + 脂肪肝 M3 模型
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.linear_model import LogisticRegressionCV

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(42)
BASE = r"D:\投稿\总院数据库\总院数据库"

cc = pd.read_pickle(BASE + r"\_clustered.pkl")
feats = ["年龄_c", "BMI_c", "HbA1c_c", "lnHOMA_IR", "lnHOMA_B"]
FEATS_CN = {"年龄_c": "年龄", "BMI_c": "BMI", "HbA1c_c": "HbA1c",
            "lnHOMA_IR": "lnHOMA-IR", "lnHOMA_B": "lnHOMA-β"}
X = StandardScaler().fit_transform(cc[feats])
lab4 = cc["亚型"].values

# ===== 1. k 选择依据 =====
sil_km, bic_gmm, sil_gmm = {}, {}, {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(X)
    sil_km[k] = silhouette_score(X, km.labels_)
    gm = GaussianMixture(n_components=k, covariance_type="full", n_init=10, random_state=42).fit(X)
    bic_gmm[k] = gm.bic(X)
    sil_gmm[k] = silhouette_score(X, gm.predict(X))
print("k-means 轮廓系数:", {k: round(v, 3) for k, v in sil_km.items()})
print("GMM BIC:", {k: round(v, 0) for k, v in bic_gmm.items()})
print("GMM 轮廓系数:", {k: round(v, 3) for k, v in sil_gmm.items()})

# ===== 2. k=3 / k=5 敏感性 =====
def crosstab_ari(labels_alt, name):
    ct = pd.crosstab(pd.Series(lab4, name="k4亚型"), pd.Series(labels_alt, name=name))
    ari = adjusted_rand_score(lab4, labels_alt)
    return ct, ari

km3 = KMeans(n_clusters=3, n_init=50, random_state=42).fit(X)
km5 = KMeans(n_clusters=5, n_init=50, random_state=42).fit(X)
ct3, ari3 = crosstab_ari(km3.labels_, "k=3")
ct5, ari5 = crosstab_ari(km5.labels_, "k=5")
print(f"\nk=3 类大小: {np.bincount(km3.labels_)}  ARI(k3,k4)={ari3:.3f}")
print(ct3.to_string())
print(f"\nk=5 类大小: {np.bincount(km5.labels_)}  ARI(k5,k4)={ari5:.3f}")
print(ct5.to_string())

# ===== 3. 方法学一致性：GMM(k=4) / Ward(k=4) vs k-means(k=4) =====
def jaccard_per_cluster(labels_alt):
    out = {}
    for cname in pd.unique(lab4):
        a = (lab4 == cname)
        best, bestj = None, -1
        for u in np.unique(labels_alt):
            b = (labels_alt == u)
            j = (a & b).sum() / (a | b).sum()
            if j > bestj: bestj, best = j, u
        out[cname] = round(bestj, 3)
    return out

gm4 = GaussianMixture(n_components=4, covariance_type="full", n_init=10, random_state=42).fit(X)
gmm_lab = gm4.predict(X)
hc = AgglomerativeClustering(n_clusters=4, linkage="ward").fit(X)
ari_gmm = adjusted_rand_score(lab4, gmm_lab)
ari_hc = adjusted_rand_score(lab4, hc.labels_)
jac_gmm = jaccard_per_cluster(gmm_lab)
jac_hc = jaccard_per_cluster(hc.labels_)
print(f"\nGMM(k=4):  ARI={ari_gmm:.3f}  逐类Jaccard={jac_gmm}")
print(f"Ward(k=4): ARI={ari_hc:.3f}  逐类Jaccard={jac_hc}")

rob_sum = pd.DataFrame({
    "指标": ["k-means轮廓系数(k=4)", "k-means轮廓系数(k=3)", "k-means轮廓系数(k=5)",
             "GMM BIC(k=4)", "GMM BIC(k=3)", "GMM BIC(k=5)",
             "ARI k-means(k=3) vs k=4", "ARI k-means(k=5) vs k=4",
             "ARI GMM(k=4) vs k-means", "ARI Ward(k=4) vs k-means"],
    "值": [round(sil_km[4], 3), round(sil_km[3], 3), round(sil_km[5], 3),
           round(bic_gmm[4], 0), round(bic_gmm[3], 0), round(bic_gmm[5], 0),
           round(ari3, 3), round(ari5, 3), round(ari_gmm, 3), round(ari_hc, 3)]})
jac_df = pd.DataFrame({"亚型": list(jac_gmm.keys()),
                       "Jaccard_GMM": list(jac_gmm.values()),
                       "Jaccard_Ward": [jac_hc[k] for k in jac_gmm.keys()]})

with pd.ExcelWriter(BASE + r"\聚类稳健性.xlsx") as w:
    rob_sum.to_excel(w, sheet_name="汇总", index=False)
    jac_df.to_excel(w, sheet_name="逐类Jaccard", index=False)
    ct3.to_excel(w, sheet_name="k3_vs_k4")
    ct5.to_excel(w, sheet_name="k5_vs_k4")

# ===== 图1：k 选择 + 方法一致性 =====
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
ax = axes[0]
ks = list(sil_km.keys())
ax.plot(ks, [sil_km[k] for k in ks], "o-", color="#084594", label="k-means")
ax.plot(ks, [sil_gmm[k] for k in ks], "s--", color="#cb181d", label="GMM")
ax.axvline(4, color="gray", ls=":", lw=1)
ax.set_xlabel("聚类数 k"); ax.set_ylabel("轮廓系数")
ax.set_title("A  轮廓系数", fontweight="bold"); ax.legend(frameon=False, fontsize=9)
ax = axes[1]
ax.plot(ks, [bic_gmm[k] for k in ks], "o-", color="#238b45")
ax.axvline(4, color="gray", ls=":", lw=1)
ax.set_xlabel("聚类数 k"); ax.set_ylabel("BIC（越低越好）")
ax.set_title("B  GMM BIC", fontweight="bold")
ax = axes[2]
mets = ["GMM", "Ward"]
aris = [ari_gmm, ari_hc]
bars = ax.bar(mets, aris, color=["#cb181d", "#756bb1"], width=0.5)
for b, v in zip(bars, aris):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
ax.set_ylim(0, 1); ax.set_ylabel("ARI vs k-means(k=4)")
ax.set_title("C  跨方法一致性", fontweight="bold")
for a in axes: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(BASE + r"\聚类稳健性.png", dpi=200, bbox_inches="tight")

# ===== 4. SHAP（线性模型精确值）=====
c_smoke = [c for c in cc.columns if c.startswith("【吸烟史】")][0]
c_hp    = [c for c in cc.columns if c.startswith("【高血压史】")][0]
c_tg    = [c for c in cc.columns if c.startswith("【TG】")][0]
c_hdl   = [c for c in cc.columns if c.startswith("【HDL-C】")][0]
c_waist = [c for c in cc.columns if c.startswith("【腰围】")][0]
glu = [c for c in cc.columns if c.startswith("【OGTT】")]
ins = [c for c in cc.columns if c.startswith("【胰岛素】")]

d = cc.copy()
d["吸烟"] = pd.to_numeric(d[c_smoke], errors="coerce")
d["高血压"] = pd.to_numeric(d[c_hp], errors="coerce")
d["TG"] = pd.to_numeric(d[c_tg], errors="coerce")
d["HDL"] = pd.to_numeric(d[c_hdl], errors="coerce")
d["腰围"] = pd.to_numeric(d[c_waist], errors="coerce")
d["FPG"] = pd.to_numeric(d[glu[0]], errors="coerce")
d["lnHOMA_IR"] = np.log(d["HOMA_IR"].clip(lower=0.01))
d["lnHOMA_B"] = np.log(d["HOMA_B"].clip(lower=0.01))
d["lnTG"] = np.log(d["TG"].clip(lower=0.01))
G = d[glu].apply(pd.to_numeric, errors="coerce")
I = d[ins].apply(pd.to_numeric, errors="coerce")
dG30 = G[glu[1]] - G[glu[0]]
d["IGI"] = (I[ins[1]] - I[ins[0]]) / dG30.where(dG30 > 0)
d["lnMatsuda"] = np.log(d["Matsuda"].clip(lower=0.01))
d["lnDI"] = np.log(d["DI"].clip(lower=0.001))
d["lnIGI"] = np.log(d["IGI"].clip(lower=0.001))
d["lnAUC_I"] = np.log(d["AUC_I"].clip(lower=0.01))
d["lnAUC_C"] = np.log(d["AUC_C"].clip(lower=0.01))
tgrid = np.array([0, 30, 60, 120, 180])
d["INS峰时"] = tgrid[I.values.argmax(axis=1)]
d["ln峰值倍数"] = np.log((I.max(axis=1) / I[ins[0]]).clip(lower=0.01))
sub_dum = pd.get_dummies(d["亚型"]).astype(float)
sub_dum.columns = [c.replace("亚型_", "") for c in sub_dum.columns]
d = pd.concat([d, sub_dum], axis=1)

PRED = ["年龄_c", "男", "BMI_c", "腰围", "HbA1c_c", "FPG",
        "lnHOMA_IR", "lnHOMA_B", "lnTG", "HDL", "吸烟", "高血压"]
DYN = ["lnMatsuda", "lnDI", "lnIGI", "lnAUC_I", "lnAUC_C", "INS峰时", "ln峰值倍数"]
SUB = list(sub_dum.columns)
PRED_CN = {"年龄_c": "年龄", "男": "男性", "BMI_c": "BMI", "腰围": "腰围", "HbA1c_c": "HbA1c",
           "FPG": "空腹血糖", "lnHOMA_IR": "lnHOMA-IR", "lnHOMA_B": "lnHOMA-β",
           "lnTG": "lnTG", "HDL": "HDL-C", "吸烟": "吸烟", "高血压": "高血压史",
           "lnMatsuda": "lnMatsuda", "lnDI": "ln处置指数", "lnIGI": "lnIGI",
           "lnAUC_I": "ln胰岛素AUC", "lnAUC_C": "lnC肽AUC", "INS峰时": "胰岛素峰时",
           "ln峰值倍数": "ln峰值倍数"}
OUT = {"脂肪肝": "脂肪肝", "斑块": "颈动脉斑块", "DPN_2条以上": "DPN(≥2条神经)", "糖网": "糖尿病视网膜病变"}

def linear_shap_importance(dd, feats, ykey):
    X = dd[feats].astype(float).values; y = dd[ykey].values.astype(int)
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    m = LogisticRegressionCV(Cs=20, penalty="l1", solver="liblinear", cv=5,
                             scoring="roc_auc", random_state=42, max_iter=5000).fit(Xs, y)
    shap_vals = Xs * m.coef_[0]          # 线性模型精确SHAP
    imp = np.abs(shap_vals).mean(axis=0)
    return pd.Series(imp, index=feats).sort_values(ascending=True)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
shap_store = {}
for j, (ykey, yname) in enumerate(OUT.items()):
    dd = d[PRED + [ykey]].dropna()
    s = linear_shap_importance(dd, PRED, ykey)
    shap_store[yname] = s
    ax = axes[0, j] if j < 3 else axes[1, 0]
    # 重新布局：4个M0 + 1个脂肪肝M3
axes_pos = {(0): (0, 0), (1): (0, 1), (2): (0, 2), (3): (1, 0)}
for j, (ykey, yname) in enumerate(OUT.items()):
    ax = axes[axes_pos[j]]
    s = shap_store[yname]
    names = [PRED_CN.get(f, f) for f in s.index]
    ax.barh(names, s.values, color="#084594")
    ax.set_title(f"{'ABCD'[j]}  {yname}（基础模型）", fontweight="bold", fontsize=11)
    ax.set_xlabel("平均 |SHAP| 值")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)

# 脂肪肝 M3 模型
dd = d[PRED + DYN + SUB + ["脂肪肝"]].dropna()
s3 = linear_shap_importance(dd, PRED + DYN + SUB, "脂肪肝").tail(12)
ax = axes[1, 1]
names = [PRED_CN.get(f, f) for f in s3.index]
ax.barh(names, s3.values, color="#cb181d")
ax.set_title("E  脂肪肝（基础+动态+亚型，前12位）", fontweight="bold", fontsize=11)
ax.set_xlabel("平均 |SHAP| 值")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=8)
shap_store["脂肪肝_M3"] = s3

axes[1, 2].axis("off")
fig.suptitle("SHAP 变量贡献排序（LASSO-logistic 线性精确 SHAP）", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(BASE + r"\SHAP汇总.png", dpi=200, bbox_inches="tight")

shap_df = pd.DataFrame({k: v.sort_values(ascending=False) for k, v in shap_store.items() if not k.endswith("M3")})
with pd.ExcelWriter(BASE + r"\SHAP贡献度.xlsx") as w:
    for k, v in shap_store.items():
        v.sort_values(ascending=False).to_frame("mean_abs_SHAP").to_excel(w, sheet_name=k[:31])

print("\nsaved: 聚类稳健性.xlsx/.png, SHAP汇总.png, SHAP贡献度.xlsx")
print("\n各结局 SHAP 前三位:")
for k, v in shap_store.items():
    top = v.sort_values(ascending=False).head(3)
    print(f"  {k}: " + ", ".join(f"{PRED_CN.get(f,f)} {val:.3f}" for f, val in top.items()))
