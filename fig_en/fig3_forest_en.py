# -*- coding: utf-8 -*-
"""Fig 3 EN: forest plot of ORs, subtypes x 4 complications"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
c_smoke = [c for c in cc.columns if c.startswith("【吸烟史】")][0]
c_hp    = [c for c in cc.columns if c.startswith("【高血压史】")][0]
c_ldl   = [c for c in cc.columns if c.startswith("【LDL-C】")][0]
c_acr   = [c for c in cc.columns if c.startswith("【尿ACR】")][0]
c_egfr  = [c for c in cc.columns if c.startswith("【eGFR】")][0]

d = cc.copy()
_acr = pd.to_numeric(d[c_acr], errors="coerce")
_egfr = pd.to_numeric(d[c_egfr], errors="coerce")
d["DKD"] = ((_acr >= 30) | (_egfr < 60)).astype(float)
d.loc[_acr.isna() & _egfr.isna(), "DKD"] = np.nan
d["吸烟"] = pd.to_numeric(d[c_smoke], errors="coerce")
d["高血压"] = pd.to_numeric(d[c_hp], errors="coerce")
d["LDL"] = pd.to_numeric(d[c_ldl], errors="coerce")
d["亚型"] = pd.Categorical(d["亚型"],
    categories=["高糖型(β相对不足)", "SIDD样(胰岛素缺乏)", "SIRD/MOD样(肥胖高IR)", "MD样(年长温和)"])

outcomes = {"脂肪肝": "Fatty liver", "斑块": "Carotid plaque",
            "DPN_2条以上": "DPN (≥2 nerves)", "糖网": "Diabetic retinopathy",
            "DKD": "Diabetic kidney disease"}
show_types = ["SIDD样(胰岛素缺乏)", "SIRD/MOD样(肥胖高IR)", "MD样(年长温和)"]
st_en = {"SIDD样(胰岛素缺乏)": "SIDD-like", "SIRD/MOD样(肥胖高IR)": "SIRD/MOD-like",
         "MD样(年长温和)": "MD-like"}
ref = "高糖型(β相对不足)"

models = {
    "M1": "",
    "M2": "+ 年龄_c + 男",
    "M3": "+ 年龄_c + 男 + 吸烟 + 高血压 + LDL",
}

results = []
for ykey, yname in outcomes.items():
    for mname, cov in models.items():
        dd = d[["亚型", ykey, "年龄_c", "男", "吸烟", "高血压", "LDL"]].dropna()
        if dd[ykey].nunique() < 2:
            continue
        f = f"Q('{ykey}') ~ C(亚型, Treatment(reference='{ref}')) {cov}"
        try:
            fit = smf.logit(f, data=dd).fit(disp=0)
        except Exception as e:
            print(f"[warn] {yname} {mname}: {e}")
            continue
        for st in show_types:
            term = [p for p in fit.params.index if st in p]
            if not term:
                continue
            term = term[0]
            b = fit.params[term]; se = fit.bse[term]; p = fit.pvalues[term]
            results.append({"outcome": yname, "model": mname, "subtype": st,
                            "OR": np.exp(b), "low": np.exp(b - 1.96*se),
                            "high": np.exp(b + 1.96*se), "p": p})

res = pd.DataFrame(results)

# ================= forest plot =================
fig, axes = plt.subplots(2, 3, figsize=(19, 10))
axes = axes.flatten()
tcolors = {"SIDD样(胰岛素缺乏)": "#d73027", "SIRD/MOD样(肥胖高IR)": "#fc8d59", "MD样(年长温和)": "#74add1"}

for ax, (ykey, yname) in zip(axes, outcomes.items()):
    sub_r = res[res["outcome"] == yname]
    ypos = 0.0
    yticks, ylabels = [], []
    for st in show_types:
        for mname, marker, fill, lab in [("M1", "o", "none", "crude"),
                                          ("M3", "s", None, "adjusted")]:
            r = sub_r[(sub_r["subtype"] == st) & (sub_r["model"] == mname)]
            yticks.append(ypos)
            ylabels.append(f"{st_en[st]}\n{lab}")
            if not r.empty:
                r = r.iloc[0]
                fc = tcolors[st] if fill is None else "none"
                ax.errorbar(r["OR"], ypos, xerr=[[r["OR"]-r["low"]], [r["high"]-r["OR"]]],
                            fmt=marker, color=tcolors[st], markerfacecolor=fc,
                            markersize=9, capsize=4, lw=1.6)
                star = "*" if r["p"] < 0.05 else ""
                ax.text(r["high"]*1.12, ypos, f"{r['OR']:.2f} ({r['low']:.2f}-{r['high']:.2f}){star}",
                        va="center", fontsize=8.5)
            ypos += 1
        ypos += 0.8
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(1, color="gray", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 60)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 30])
    ax.set_xticklabels(["0.1","0.2","0.5","1","2","5","10","30"])
    ax.set_title(yname, fontsize=12, fontweight="bold")
    ax.set_xlabel("OR (log scale, reference = Hyperglycaemic)")
    ax.spines[["top", "right"]].set_visible(False)

axes[5].axis("off")
fig.suptitle("Complication risk at diagnosis across four T2DM subtypes "
             "(logistic regression; circle = crude, square = adjusted for age/sex/smoking/hypertension/LDL-C)",
             fontsize=12, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(r"D:\投稿\总院数据库\总院数据库\fig3_forest_OR_EN.png", dpi=300, bbox_inches="tight")
print("saved: fig3_forest_OR_EN.png")
