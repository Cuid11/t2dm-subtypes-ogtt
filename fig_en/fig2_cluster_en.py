# -*- coding: utf-8 -*-
"""Fig 2 EN: subtype phenotypes heatmap + complication prevalence"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
# DKD: UACR ≥30 mg/g or eGFR <60 mL/min/1.73m2
c_acr = [c for c in cc.columns if c.startswith("【尿ACR】")][0]
c_egfr = [c for c in cc.columns if c.startswith("【eGFR】")][0]
_acr = pd.to_numeric(cc[c_acr], errors="coerce")
_egfr = pd.to_numeric(cc[c_egfr], errors="coerce")
cc["DKD"] = ((_acr >= 30) | (_egfr < 60)).astype(float)
cc.loc[_acr.isna() & _egfr.isna(), "DKD"] = np.nan
order_cn = ["SIDD样(胰岛素缺乏)", "SIRD/MOD样(肥胖高IR)", "高糖型(β相对不足)", "MD样(年长温和)"]
order_en = ["SIDD-like\n(insulin-deficient)", "SIRD/MOD-like\n(obese, high IR)",
            "Hyperglycaemic\n(relative beta-deficit)", "MD-like\n(older, mild)"]
colors = dict(zip(order_cn, ["#d73027", "#fc8d59", "#4575b4", "#74add1"]))

fig, axes = plt.subplots(1, 2, figsize=(14.5, 6), gridspec_kw={"width_ratios": [1, 1.35]})

# ---- A: phenotype heatmap (z-scores) ----
feats_show = ["年龄_c", "BMI_c", "HbA1c_c", "lnHOMA_IR", "lnHOMA_B"]
feat_names = ["Age", "BMI", "HbA1c", "ln HOMA-IR", "ln HOMA-β"]
prof_z = cc.groupby("亚型")[feats_show].mean().reindex(order_cn)
z = (prof_z - cc[feats_show].mean()) / cc[feats_show].std()
im = axes[0].imshow(z.values, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
axes[0].set_xticks(range(5)); axes[0].set_xticklabels(feat_names, fontsize=10)
for i in range(4):
    for j in range(5):
        raw = prof_z.iloc[i, j]
        txt = f"{raw:.1f}" if j < 3 else f"{raw:.2f}"
        axes[0].text(j, i, txt, ha="center", va="center", fontsize=9.5,
                     color="white" if abs(z.values[i, j]) > 0.9 else "black")
ns = cc["亚型"].value_counts().reindex(order_cn)
axes[0].set_yticks(range(4))
axes[0].set_yticklabels([f"{o}\n(n={ns[c]})" for o, c in zip(order_en, order_cn)], fontsize=9.5)
axes[0].set_title("A  Subtype phenotypes (colour = z-score; numbers = means on the clustering-variable scale (ln indices as mean of ln))",
                  fontsize=11.5, fontweight="bold")
plt.colorbar(im, ax=axes[0], fraction=0.03, pad=0.02)

# ---- B: complication prevalence ----
comp_map = [("脂肪肝", "Fatty liver"), ("斑块", "Carotid plaque"),
            ("DPN_2条以上", "DPN (≥2 nerves)"), ("糖网", "Diabetic retinopathy"),
            ("DKD", "Diabetic kidney disease")]
x = np.arange(4); w = 0.16
for k, (ckey, cname) in enumerate(comp_map):
    vals = [cc.loc[cc["亚型"] == o, ckey].mean() * 100 for o in order_cn]
    axes[1].bar(x + (k - 2) * w, vals, w, label=cname,
                color=plt.cm.Set2(k), edgecolor="white")
    for xi, v in zip(x, vals):
        axes[1].text(xi + (k - 2) * w, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
axes[1].set_xticks(x)
axes[1].set_xticklabels(order_en, fontsize=9)
axes[1].set_ylabel("Prevalence (%)")
axes[1].set_ylim(0, 105)
axes[1].legend(frameon=False, fontsize=9, loc="upper left")
axes[1].set_title("B  Complication prevalence at diagnosis by subtype (chi-square test)",
                  fontsize=11.5, fontweight="bold")
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(r"D:\投稿\总院数据库\总院数据库\fig2_cluster_phenotypes_EN.png", dpi=300, bbox_inches="tight")
print("saved: fig2_cluster_phenotypes_EN.png")
