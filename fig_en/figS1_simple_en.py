# -*- coding: utf-8 -*-
"""Fig S1 EN: simple surrogate indices vs OGTT-derived gold standards (AUC heatmap)"""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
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
d["TG"]  = pd.to_numeric(d[c_tg], errors="coerce")
d["GGT"] = pd.to_numeric(d[c_ggt], errors="coerce")
d["腰围"] = pd.to_numeric(d[c_waist], errors="coerce")
d["WBC"] = pd.to_numeric(d[c_wbc], errors="coerce")
d["NEU"] = pd.to_numeric(d[c_neu], errors="coerce")
d["FPG"] = pd.to_numeric(d[c_fpg], errors="coerce")

tg_mg, fpg_mg = d["TG"] * 88.57, d["FPG"] * 18
d["TyG"] = np.log(tg_mg * fpg_mg / 2)
d["TyG_BMI"] = d["TyG"] * d["BMI_c"]
d["FLI"] = (np.exp(0.953*np.log(d["TG"] * 88.57) + 0.139*d["BMI_c"] + 0.718*np.log(d["GGT"]) + 0.053*d["腰围"] - 15.745)
            / (1 + np.exp(0.953*np.log(d["TG"] * 88.57) + 0.139*d["BMI_c"] + 0.718*np.log(d["GGT"]) + 0.053*d["腰围"] - 15.745)) * 100)
male = d["男"] == 1
d["LAP"] = np.where(male, (d["腰围"]-65)*d["TG"], (d["腰围"]-58)*d["TG"])
d.loc[d["LAP"] < 0, "LAP"] = np.nan
d["NLR"] = d["NEU"] / (d["WBC"] - d["NEU"])
d.loc[(d["WBC"] - d["NEU"]) <= 0, "NLR"] = np.nan

INDICES = ["TyG", "TyG_BMI", "FLI", "LAP", "NLR", "HOMA_IR", "Matsuda", "HOMA_B"]
CN = {"TyG":"TyG", "TyG_BMI":"TyG-BMI", "FLI":"FLI", "LAP":"LAP", "NLR":"NLR",
      "HOMA_IR":"HOMA-IR", "Matsuda":"Matsuda", "HOMA_B":"HOMA-β"}
OUT = {"脂肪肝": "Fatty liver", "斑块": "Carotid plaque",
       "DPN_2条以上": "DPN (≥2 nerves)", "糖网": "Diabetic retinopathy"}

rows = {}
for ykey, yname in OUT.items():
    r = {}
    for ind in INDICES:
        dd = d[[ind, ykey]].dropna()
        v = dd[ind].values.astype(float)
        y = dd[ykey].values.astype(int)
        v = np.where(np.isfinite(v), v, np.nan)
        m = ~np.isnan(v)
        if m.sum() < 30 or len(np.unique(y[m])) < 2:
            r[CN[ind]] = np.nan; continue
        r[CN[ind]] = roc_auc_score(y[m], v[m])
    rows[yname] = r

res = pd.DataFrame(rows).T
mat = res[[CN[i] for i in INDICES]].astype(float).T

fig, ax = plt.subplots(figsize=(10.5, 5.2))
im = ax.imshow(mat.values, cmap="RdYlBu_r", vmin=0.5, vmax=0.85, aspect="auto")
ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, fontsize=9.5)
ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index, fontsize=10)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.75 else "black")
ax.set_title("Benchmarking of simple surrogate indices against OGTT-derived indices: single-index AUC\n"
             "(newly diagnosed, treatment-naïve T2DM; analysis n = 190–310 by outcome)", fontsize=11.5, fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="AUC")
plt.tight_layout()
plt.savefig(r"D:\投稿\总院数据库\总院数据库\figS1_simple_indices_EN.png", dpi=300, bbox_inches="tight")
print("saved: figS1_simple_indices_EN.png")
print(mat.round(3).to_string())
