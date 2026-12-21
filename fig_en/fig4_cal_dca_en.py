# -*- coding: utf-8 -*-
"""Fig 4 EN: calibration curves + DCA (LASSO-logistic, 4 complications)"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(42)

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
d["TG"] = pd.to_numeric(d[c_tg], errors="coerce")
d["HDL"] = pd.to_numeric(d[c_hdl], errors="coerce")
d["腰围"] = pd.to_numeric(d[c_waist], errors="coerce")
d["FPG"] = pd.to_numeric(d[c_fpg], errors="coerce")
d["lnHOMA_B"] = np.log(d["HOMA_B"].clip(lower=0.01))
d["lnHOMA_IR"] = np.log(d["HOMA_IR"].clip(lower=0.01))
d["lnTG"] = np.log(d["TG"].clip(lower=0.01))

PRED = ["年龄_c", "男", "BMI_c", "腰围", "HbA1c_c", "FPG",
        "lnHOMA_IR", "lnHOMA_B", "lnTG", "HDL", "吸烟", "高血压"]
OUT = {"斑块": "Carotid plaque", "脂肪肝": "Fatty liver",
       "糖网": "Diabetic retinopathy", "DPN_2条以上": "DPN (≥2 nerves)"}

summary = {}
models = {}
for ykey, yname in OUT.items():
    dd = d[PRED + [ykey]].dropna()
    X = dd[PRED].values; y = dd[ykey].values.astype(int)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    lasso = LogisticRegressionCV(Cs=20, penalty="l1", solver="liblinear",
                                 cv=5, scoring="roc_auc", random_state=42, max_iter=5000)
    lasso.fit(Xs, y)
    auc_app = roc_auc_score(y, lasso.predict_proba(Xs)[:, 1])
    optims = []
    for b in range(300):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2: continue
        try:
            m = LogisticRegression(C=lasso.C_[0], penalty="l1", solver="liblinear", max_iter=5000)
            m.fit(Xs[idx], y[idx])
            auc_b = roc_auc_score(y[idx], m.predict_proba(Xs[idx])[:, 1])
            auc_o = roc_auc_score(y, m.predict_proba(Xs)[:, 1])
            optims.append(auc_b - auc_o)
        except Exception:
            pass
    auc_cor = auc_app - np.mean(optims)
    coef = pd.Series(lasso.coef_[0], index=PRED)
    sel = coef[coef != 0].index.tolist()
    summary[yname] = {"AUC_cor": auc_cor}
    if sel:
        Xr = sm.add_constant(dd[sel].astype(float))
        fit_r = sm.Logit(y, Xr).fit(disp=0)
        models[yname] = (y, fit_r.predict(Xr).values)
    else:
        models[yname] = (y, lasso.predict_proba(Xs)[:, 1])
    print(yname, "corrected AUC:", round(auc_cor, 3))

fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
for j, (ykey, yname) in enumerate(OUT.items()):
    y, p_hat = models[yname]
    axc = axes[0, j]
    df_cal = pd.DataFrame({"p": p_hat, "y": y})
    df_cal["bin"] = pd.qcut(df_cal["p"], 10, duplicates="drop")
    cal = df_cal.groupby("bin", observed=True).agg(pm=("p", "mean"), ym=("y", "mean"))
    axc.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
    axc.plot(cal["pm"], cal["ym"], "o-", color="#084594", label="Model (apparent)")
    axc.set_xlabel("Predicted probability"); axc.set_ylabel("Observed prevalence")
    axc.set_title(f"{yname}\ncorrected AUC = {summary[yname]['AUC_cor']:.2f}",
                  fontsize=11, fontweight="bold")
    axc.legend(frameon=False, fontsize=8, loc="upper left")
    axc.spines[["top", "right"]].set_visible(False)
    axd = axes[1, j]
    ths = np.linspace(0.05, 0.85, 60)
    nb_model, nb_all = [], []
    n = len(y); prev = y.mean()
    for t in ths:
        pred_pos = p_hat >= t
        tp = ((pred_pos) & (y == 1)).sum(); fp = ((pred_pos) & (y == 0)).sum()
        nb_model.append(tp / n - fp / n * t / (1 - t))
        nb_all.append(prev - (1 - prev) * t / (1 - t))
    axd.plot(ths, nb_model, color="#084594", lw=1.8, label="Model")
    axd.plot(ths, nb_all, color="#cb181d", lw=1.4, label="Screen all")
    axd.axhline(0, color="gray", lw=1.2, label="Screen none")
    axd.set_xlabel("Threshold probability"); axd.set_ylabel("Net benefit")
    axd.set_ylim(-0.15, max(0.45, prev))
    axd.legend(frameon=False, fontsize=8)
    axd.spines[["top", "right"]].set_visible(False)

fig.suptitle("Discrimination models for complications at diagnosis in newly diagnosed T2DM "
             "(LASSO-logistic; source cohort n = 339; analysis samples n = 187–287)", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(r"D:\投稿\总院数据库\总院数据库\fig4_model_cal_dca_EN.png", dpi=300, bbox_inches="tight")
print("saved: fig4_model_cal_dca_EN.png")
