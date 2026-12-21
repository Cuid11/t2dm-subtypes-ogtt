# -*- coding: utf-8 -*-
"""Fig S2 EN: RCS dose-response of OGTT phenotype indices vs complications"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from patsy import dmatrix, build_design_matrices
from scipy import stats as st

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
d = cc.copy()

exposures = {"HOMA_IR": "HOMA-IR", "Matsuda": "Matsuda index",
             "HbA1c_c": "HbA1c (%)", "BMI_c": "BMI (kg/m²)"}
outcomes = {"脂肪肝": "Fatty liver", "斑块": "Carotid plaque",
            "DPN_2条以上": "DPN (≥2 nerves)"}

fig, axes = plt.subplots(4, 3, figsize=(13, 13))
rcs_p = {}
for i, (xcol, xname) in enumerate(exposures.items()):
    for j, (ycol, yname) in enumerate(outcomes.items()):
        ax = axes[i, j]
        dd = d[[xcol, ycol, "年龄_c", "男"]].dropna()
        x = dd[xcol].values
        lo, hi = np.percentile(x, [1, 99])
        dd = dd[(dd[xcol] >= lo) & (dd[xcol] <= hi)]
        Xs = dmatrix(f"cr({xcol}, df=3)", data=dd, return_type="dataframe")
        Xs_full = pd.concat([Xs.reset_index(drop=True),
                             dd[["年龄_c", "男"]].reset_index(drop=True)], axis=1)
        fit = sm.Logit(dd[ycol].values, sm.add_constant(Xs_full)).fit(disp=0)
        Xl_full = pd.concat([dd[[xcol]].reset_index(drop=True),
                             dd[["年龄_c", "男"]].reset_index(drop=True)], axis=1)
        fit_l = sm.Logit(dd[ycol].values, sm.add_constant(Xl_full)).fit(disp=0)
        lr = 2 * (fit.llf - fit_l.llf)
        p_nonlin = 1 - st.chi2.cdf(lr, fit.df_model - fit_l.df_model)
        rcs_p[(xname, yname)] = p_nonlin
        grid = np.linspace(lo, hi, 100)
        Xg = build_design_matrices([Xs.design_info], {xcol: grid})[0]
        Xg_df = pd.DataFrame(np.asarray(Xg), columns=Xs.columns)
        Xg_df["年龄_c"] = dd["年龄_c"].mean()
        Xg_df["男"] = dd["男"].mean()
        Xf = sm.add_constant(Xs_full)
        Xg_c = sm.add_constant(Xg_df, has_constant="add")
        Xg_c = Xg_c[Xf.columns]
        pr = fit.get_prediction(Xg_c).summary_frame()
        ax.plot(grid, pr["predicted"], color="#084594", lw=1.8)
        ax.fill_between(grid, pr["ci_lower"], pr["ci_upper"], color="#084594", alpha=0.18)
        ax.plot(dd[xcol], np.full(len(dd), -0.04), "|", color="gray", ms=3, alpha=0.35, clip_on=False)
        ax.set_ylim(0, 1.0)
        star = "*" if p_nonlin < 0.05 else ""
        ax.set_title(f"{yname} ~ {xname}\nP(non-linear) = {p_nonlin:.3f}{star}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 3: ax.set_xlabel(xname, fontsize=9)
        if j == 0: ax.set_ylabel("Predicted probability", fontsize=9)

fig.suptitle("Dose–response of metabolic indices with complications at diagnosis\n"
             "(restricted cubic splines, adjusted for age and sex; grey ticks = data density)",
             fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(r"D:\投稿\总院数据库\总院数据库\figS2_rcs_doseresponse_EN.png", dpi=300, bbox_inches="tight")
print("saved: figS2_rcs_doseresponse_EN.png")
