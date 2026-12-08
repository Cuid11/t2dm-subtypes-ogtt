# -*- coding: utf-8 -*-
"""加料③：简易指标(TyG/TyG-BMI/FLI/LAP/NLR) vs OGTT金标准 预测效能对比"""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")

c_tg   = [c for c in cc.columns if c.startswith("【TG】")][0]
c_hdl  = [c for c in cc.columns if c.startswith("【HDL-C】")][0]
c_ggt  = [c for c in cc.columns if c.startswith("【GGT】")][0]
c_waist= [c for c in cc.columns if c.startswith("【腰围】")][0]
c_wbc  = [c for c in cc.columns if c.startswith("【血常规】 白细胞")][0]
c_neu  = [c for c in cc.columns if c.startswith("【血常规】 中性粒细胞")][0]
c_fpg  = [c for c in cc.columns if c.startswith("【OGTT】")][0]

d = cc.copy()
d["TG"]  = pd.to_numeric(d[c_tg], errors="coerce")     # mmol/L
d["GGT"] = pd.to_numeric(d[c_ggt], errors="coerce")
d["腰围"] = pd.to_numeric(d[c_waist], errors="coerce")
d["WBC"] = pd.to_numeric(d[c_wbc], errors="coerce")
d["NEU"] = pd.to_numeric(d[c_neu], errors="coerce")
d["FPG"] = pd.to_numeric(d[c_fpg], errors="coerce")    # mmol/L

# 指标计算（单位换算：TG mmol/L×88.57→mg/dL, FPG mmol/L×18→mg/dL）
tg_mg, fpg_mg = d["TG"] * 88.57, d["FPG"] * 18
d["TyG"] = np.log(tg_mg * fpg_mg / 2)
d["TyG_BMI"] = d["TyG"] * d["BMI_c"]
d["FLI"] = (np.exp(0.953*np.log(d["TG"]) + 0.139*d["BMI_c"] + 0.718*np.log(d["GGT"]) + 0.053*d["腰围"] - 15.745)
            / (1 + np.exp(0.953*np.log(d["TG"]) + 0.139*d["BMI_c"] + 0.718*np.log(d["GGT"]) + 0.053*d["腰围"] - 15.745)) * 100)
# LAP: 男(腰围-65)×TG, 女(腰围-58)×TG
male = d["男"] == 1
d["LAP"] = np.where(male, (d["腰围"]-65)*d["TG"], (d["腰围"]-58)*d["TG"])
d.loc[d["LAP"] < 0, "LAP"] = np.nan
d["NLR"] = d["NEU"] / (d["WBC"] - d["NEU"])
d.loc[(d["WBC"] - d["NEU"]) <= 0, "NLR"] = np.nan

INDICES = ["TyG", "TyG_BMI", "FLI", "LAP", "NLR", "HOMA_IR", "Matsuda", "HOMA_B"]
CN = {"TyG":"TyG", "TyG_BMI":"TyG-BMI", "FLI":"FLI", "LAP":"LAP", "NLR":"NLR",
      "HOMA_IR":"HOMA-IR", "Matsuda":"Matsuda", "HOMA_B":"HOMA-β"}
OUT = {"脂肪肝": "脂肪肝", "斑块": "颈动脉斑块", "DPN_2条以上": "DPN(≥2条)", "糖网": "糖网"}

def delong_p(y, p1, p2):
    """简化DeLong: 用bootstrap差值近似"""
    rng = np.random.default_rng(7)
    diffs = []
    y = np.asarray(y)
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2: continue
        diffs.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p2[idx]))
    diffs = np.array(diffs)
    se = diffs.std()
    if se == 0: return 1.0
    z = (roc_auc_score(y, p1) - roc_auc_score(y, p2)) / se
    return 2 * (1 - stats.norm.cdf(abs(z)))

rows = {}
for ykey, yname in OUT.items():
    r = {}
    aucs = {}
    for ind in INDICES:
        dd = d[[ind, ykey]].dropna()
        v = dd[ind].values.astype(float)
        y = dd[ykey].values.astype(int)
        v = np.where(np.isfinite(v), v, np.nan)
        m = ~np.isnan(v)
        if m.sum() < 30 or len(np.unique(y[m])) < 2:
            r[CN[ind]] = "—"; continue
        a = roc_auc_score(y[m], v[m])
        aucs[ind] = (a, y[m], v[m])
        r[CN[ind]] = f"{a:.3f}"
    # 每个结局的最佳简易指标 vs HOMA-IR 的DeLong
    simple = ["TyG", "TyG_BMI", "FLI", "LAP", "NLR"]
    cand = [s for s in simple if s in aucs]
    if cand and "HOMA_IR" in aucs:
        best = max(cand, key=lambda s: aucs[s][0])
        # 用共同非缺失子集
        dd2 = d[[best, "HOMA_IR", ykey]].dropna()
        y2 = dd2[ykey].values.astype(int)
        p = delong_p(y2, dd2[best].values.astype(float), dd2["HOMA_IR"].values.astype(float))
        r["最佳简易指标 vs HOMA-IR"] = f"{CN[best]} ({aucs[best][0]:.3f} vs {aucs['HOMA_IR'][0]:.3f}, P={p:.3f})"
    r["n范围"] = f"{d[ykey].notna().sum()}"
    rows[yname] = r

res = pd.DataFrame(rows).T
pd.set_option("display.width", 250)
print("===== 单指标AUC对比 =====")
print(res.to_string())
res.to_excel(r"D:\投稿\总院数据库\总院数据库\简易指标AUC对比.xlsx")

# 图：热图式AUC对比
fig, ax = plt.subplots(figsize=(9.5, 5.2))
mat = res[[CN[i] for i in INDICES]].replace("—", np.nan).astype(float).T
im = ax.imshow(mat.values, cmap="RdYlBu_r", vmin=0.5, vmax=0.85, aspect="auto")
ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, fontsize=10)
ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index, fontsize=10)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.75 else "black")
ax.set_title("简易指标 vs OGTT衍生金标准：单指标预测并发症AUC\n(初发未用药T2DM, n=339)", fontsize=12, fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="AUC")
plt.tight_layout()
plt.savefig(r"D:\投稿\总院数据库\总院数据库\simple_indices_auc.png", dpi=200, bbox_inches="tight")
print("saved: simple_indices_auc.png")
