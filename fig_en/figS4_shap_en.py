# -*- coding: utf-8 -*-
"""Fig S4 EN: SHAP variable attribution (exact linear SHAP, LASSO-logistic)"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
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
d = pd.concat([d, sub_dum], axis=1)

PRED = ["年龄_c", "男", "BMI_c", "腰围", "HbA1c_c", "FPG",
        "lnHOMA_IR", "lnHOMA_B", "lnTG", "HDL", "吸烟", "高血压"]
DYN = ["lnMatsuda", "lnDI", "lnIGI", "lnAUC_I", "lnAUC_C", "INS峰时", "ln峰值倍数"]
SUB = list(sub_dum.columns)
PRED_EN = {"年龄_c": "Age", "男": "Male", "BMI_c": "BMI", "腰围": "Waist circumference",
           "HbA1c_c": "HbA1c", "FPG": "FPG", "lnHOMA_IR": "log HOMA-IR", "lnHOMA_B": "log HOMA-β",
           "lnTG": "log TG", "HDL": "HDL-C", "吸烟": "Smoking", "高血压": "Hypertension",
           "lnMatsuda": "log Matsuda", "lnDI": "log disposition index", "lnIGI": "log IGI",
           "lnAUC_I": "log insulin AUC", "lnAUC_C": "log C-peptide AUC",
           "INS峰时": "Insulin peak time", "ln峰值倍数": "log peak ratio",
           "SIDD样(胰岛素缺乏)": "SIDD-like", "SIRD/MOD样(肥胖高IR)": "SIRD/MOD-like",
           "高糖型(β相对不足)": "Hyperglycaemic", "MD样(年长温和)": "MD-like"}
OUT = {"脂肪肝": "Fatty liver", "斑块": "Carotid plaque",
       "DPN_2条以上": "DPN (≥2 nerves)", "糖网": "Diabetic retinopathy"}

def linear_shap_importance(dd, feats, ykey):
    X = dd[feats].astype(float).values; y = dd[ykey].values.astype(int)
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    m = LogisticRegressionCV(Cs=20, penalty="l1", solver="liblinear", cv=5,
                             scoring="roc_auc", random_state=42, max_iter=5000).fit(Xs, y)
    shap_vals = Xs * m.coef_[0]
    imp = np.abs(shap_vals).mean(axis=0)
    return pd.Series(imp, index=feats).sort_values(ascending=True)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes_pos = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (1, 0)}
for j, (ykey, yname) in enumerate(OUT.items()):
    dd = d[PRED + [ykey]].dropna()
    s = linear_shap_importance(dd, PRED, ykey)
    ax = axes[axes_pos[j]]
    names = [PRED_EN.get(f, f) for f in s.index]
    ax.barh(names, s.values, color="#084594")
    ax.set_title(f"{'ABCD'[j]}  {yname} (baseline model)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Mean |SHAP| value")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)

dd = d[PRED + DYN + SUB + ["脂肪肝"]].dropna()
s3 = linear_shap_importance(dd, PRED + DYN + SUB, "脂肪肝").tail(12)
ax = axes[1, 1]
names = [PRED_EN.get(f, f) for f in s3.index]
ax.barh(names, s3.values, color="#cb181d")
ax.set_title("E  Fatty liver (M3: baseline + curve indices + subtype, top 12)",
             fontweight="bold", fontsize=11)
ax.set_xlabel("Mean |SHAP| value")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=8)

axes[1, 2].axis("off")
fig.suptitle("Variable attribution by exact linear SHAP (LASSO-logistic)",
             fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(r"D:\投稿\总院数据库\总院数据库\figS4_shap_EN.png", dpi=300, bbox_inches="tight")
print("saved: figS4_shap_EN.png")
