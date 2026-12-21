# -*- coding: utf-8 -*-
"""Fig 5 EN: 8 algorithms x 4 outcomes, repeated 5-fold CV AUC comparison"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
import lightgbm as lgb

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
c_smoke = [c for c in cc.columns if c.startswith("【吸烟史】")][0]
c_hp    = [c for c in cc.columns if c.startswith("【高血压史】")][0]
c_tg    = [c for c in cc.columns if c.startswith("【TG】")][0]
c_hdl   = [c for c in cc.columns if c.startswith("【HDL-C】")][0]
c_waist = [c for c in cc.columns if c.startswith("【腰围】")][0]
c_fpg   = [c for c in cc.columns if c.startswith("【OGTT】")][0]

d = cc.copy()
d["吸烟"] = pd.to_numeric(d[c_smoke], errors="coerce")
d["高血压"] = pd.to_numeric(d[c_hp], errors="coerce")
d["lnTG"] = np.log(pd.to_numeric(d[c_tg], errors="coerce").clip(lower=0.01))
d["HDL"] = pd.to_numeric(d[c_hdl], errors="coerce")
d["腰围"] = pd.to_numeric(d[c_waist], errors="coerce")
d["FPG"] = pd.to_numeric(d[c_fpg], errors="coerce")
d["lnHOMA_IR"] = np.log(d["HOMA_IR"].clip(lower=0.01))
d["lnHOMA_B"] = np.log(d["HOMA_B"].clip(lower=0.01))

PRED = ["年龄_c", "男", "BMI_c", "腰围", "HbA1c_c", "FPG",
        "lnHOMA_IR", "lnHOMA_B", "lnTG", "HDL", "吸烟", "高血压"]
OUT = {"脂肪肝": "Fatty liver", "斑块": "Carotid plaque",
       "DPN_2条以上": "DPN (≥2 nerves)", "糖网": "Diabetic retinopathy"}

MODELS = {
    "LASSO-logistic": LogisticRegression(C=0.1, penalty="l1", solver="liblinear", max_iter=5000),
    "Logistic (full)": LogisticRegression(max_iter=5000),
    "Random forest": RandomForestClassifier(400, random_state=42, n_jobs=-1),
    "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                    random_state=42, verbose=-1, n_jobs=-1),
    "GBM": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
    "SVM-RBF": SVC(C=1.0, probability=True, random_state=42),
    "MLP neural net": MLPClassifier(hidden_layer_sizes=(16,), max_iter=3000, random_state=42),
    "Naive Bayes": GaussianNB(),
}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
all_res = {}
for ykey, yname in OUT.items():
    dd = d[PRED + [ykey]].dropna()
    X = StandardScaler().fit_transform(dd[PRED].values)
    y = dd[ykey].values.astype(int)
    r = {}
    for mname, mdl in MODELS.items():
        try:
            sc = cross_val_score(mdl, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
            r[mname] = (sc.mean(), sc.std())
        except Exception as e:
            r[mname] = (np.nan, np.nan)
            print(f"[warn] {yname}/{mname}: {e}")
    all_res[yname] = r
    best = max(r, key=lambda k: r[k][0])
    print(f"{yname} (n={len(y)}): best={best} AUC={r[best][0]:.3f}")

fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), sharey=True)
# 莫兰迪低饱和配色（8 色）
MORANDI = ["#8C9CB3", "#C4A69D", "#A8B5A0", "#B8A9C9",
           "#D1BFA7", "#7F9AA8", "#C98E8E", "#9BA3A8"]
colors = MORANDI
for ax, (ykey, yname) in zip(axes, OUT.items()):
    r = all_res[yname]
    names = list(r.keys()); means = [r[k][0] for k in names]; sds = [r[k][1] for k in names]
    order = np.argsort(means)[::-1]
    ax.bar(range(len(names)), [means[i] for i in order],
           yerr=[sds[i] for i in order], capsize=3,
           color=[colors[i] for i in order], edgecolor="white")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([names[i] for i in order], rotation=38, ha="right", fontsize=8.5)
    for xi, i in enumerate(order):
        ax.text(xi, means[i] + sds[i] + 0.012, f"{means[i]:.3f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_ylim(0.4, 1.0)
    ax.set_title(yname, fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("AUC (5-fold × 3-repeat CV, mean ± SD)")
fig.suptitle("Discriminating complications at diagnosis in newly diagnosed T2DM: "
             "comparison of 8 algorithms (12 predictors)", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(r"D:\投稿\总院数据库\总院数据库\fig5_model_comparison_EN.png", dpi=300, bbox_inches="tight")
print("saved: fig5_model_comparison_EN.png")
