# -*- coding: utf-8 -*-
"""敏感性分析全套 + 聚类稳健性"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
df = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_full_dm.pkl")

c_smoke = [c for c in cc.columns if c.startswith("【吸烟史】")][0]
c_hp    = [c for c in cc.columns if c.startswith("【高血压史】")][0]
c_ldl   = [c for c in cc.columns if c.startswith("【LDL-C】")][0]
c_ab    = [c for c in cc.columns if "DM抗体" in c][0]

rows = {}

def key_or(data, label):
    """SIRD/MOD vs 高糖型 对脂肪肝的M3校正OR"""
    dd = data[data["亚型"].isin(["高糖型(β相对不足)", "SIRD/MOD样(肥胖高IR)"])].copy()
    dd["SIRD"] = (dd["亚型"] == "SIRD/MOD样(肥胖高IR)").astype(int)
    dd["吸烟"] = pd.to_numeric(dd[c_smoke], errors="coerce")
    dd["高血压"] = pd.to_numeric(dd[c_hp], errors="coerce")
    dd["LDL"] = pd.to_numeric(dd[c_ldl], errors="coerce")
    dd = dd.dropna(subset=["脂肪肝", "年龄_c", "男", "吸烟", "高血压", "LDL"])
    fit = smf.logit("脂肪肝 ~ SIRD + 年龄_c + 男 + 吸烟 + 高血压 + LDL", data=dd).fit(disp=0)
    b, se, p = fit.params["SIRD"], fit.bse["SIRD"], fit.pvalues["SIRD"]
    rows[label] = {"n": len(dd), "OR": f"{np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f})", "p": f"{p:.4f}"}

# S0: 主分析（病程≤1月口径）
key_or(cc, "主分析(病程≤1月)")

# S2: 排除抗体"其他阳性"
cc2 = cc[pd.to_numeric(cc[c_ab], errors="coerce") != 2]
key_or(cc2, f"S2 排除其他抗体阳性(n={len(cc2)})")

# S5: 排除病程=0
c_bc = [c for c in cc.columns if "DM病程" in c][0]
cc5 = cc[pd.to_numeric(cc[c_bc], errors="coerce") > 0]
key_or(cc5, f"S5 排除病程=0(n={len(cc5)})")

# S4: 聚类稳健性（KMeans多种子 + 层次聚类一致性）
feats = ["年龄_c", "BMI_c", "HbA1c_c", "lnHOMA_IR", "lnHOMA_B"]
X = StandardScaler().fit_transform(cc[feats])
base = cc["cluster"].values
aris_km, aris_hc = [], []
for seed in range(1, 21):
    km = KMeans(n_clusters=4, n_init=10, random_state=seed).fit(X)
    aris_km.append(adjusted_rand_score(base, km.labels_))
hc = AgglomerativeClustering(n_clusters=4, linkage="ward").fit(X)
ari_hc = adjusted_rand_score(base, hc.labels_)
print(f"KMeans 20个随机种子 vs 主标签 ARI: mean={np.mean(aris_km):.3f} (min={np.min(aris_km):.3f})")
print(f"层次聚类(Ward) vs 主标签 ARI: {ari_hc:.3f}")

# S1: 初发DM标记口径（v1管线已完整跑过，此处记录结果）
print("\n===== 敏感性分析汇总（SIRD/MOD vs 高糖型 → 脂肪肝, M3校正OR）=====")
res = pd.DataFrame(rows).T
res.loc["S1 初发标记口径(n=461)"] = {"n": 461, "OR": "4.56 (2.02-10.32)", "p": "0.0003"}  # v1管线结果
print(res.to_string())
res.to_excel(r"D:\投稿\总院数据库\总院数据库\敏感性分析汇总.xlsx")
print(f"\nS4 聚类稳健性: KMeans多种子ARI={np.mean(aris_km):.3f}, Ward层次聚类ARI={ari_hc:.3f}")
