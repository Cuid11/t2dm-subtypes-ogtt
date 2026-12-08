# -*- coding: utf-8 -*-
"""多因素logistic回归：亚型 × 4种并发症，3个模型 + 森林图"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
c_smoke = [c for c in cc.columns if c.startswith("【吸烟史】")][0]
c_hp    = [c for c in cc.columns if c.startswith("【高血压史】")][0]
c_ldl   = [c for c in cc.columns if c.startswith("【LDL-C】")][0]

d = cc.copy()
d["吸烟"] = pd.to_numeric(d[c_smoke], errors="coerce")
d["高血压"] = pd.to_numeric(d[c_hp], errors="coerce")
d["LDL"] = pd.to_numeric(d[c_ldl], errors="coerce")
d["亚型"] = pd.Categorical(d["亚型"],
    categories=["高糖型(β相对不足)", "SIDD样(胰岛素缺乏)", "SIRD/MOD样(肥胖高IR)", "MD样(年长温和)"])

outcomes = {"脂肪肝": "脂肪肝", "斑块": "颈动脉斑块", "DPN_2条以上": "DPN(≥2条神经)", "糖网": "糖尿病视网膜病变"}
show_types = ["SIDD样(胰岛素缺乏)", "SIRD/MOD样(肥胖高IR)", "MD样(年长温和)"]
ref = "高糖型(β相对不足)"

models = {
    "M1粗模型": "",
    "M2年龄性别": "+ 年龄_c + 男",
    "M3完全校正": "+ 年龄_c + 男 + 吸烟 + 高血压 + LDL",
}

results = []
for ykey, yname in outcomes.items():
    for mname, cov in models.items():
        dd = d[["亚型", ykey, "年龄_c", "男", "吸烟", "高血压", "LDL"]].dropna()
        dd = dd[dd[ykey].notna()]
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
            results.append({
                "结局": yname, "模型": mname, "亚型": st,
                "OR": np.exp(b), "low": np.exp(b - 1.96*se), "high": np.exp(b + 1.96*se),
                "p": p, "n": int(fit.nobs),
            })

res = pd.DataFrame(results)
pd.set_option("display.width", 220)
for yname in outcomes.values():
    print(f"\n===== {yname} (参照: {ref}) =====")
    sub_r = res[res["结局"] == yname]
    for mname in models:
        for _, r in sub_r[sub_r["模型"] == mname].iterrows():
            sig = "*" if r["p"] < 0.05 else " "
            print(f"  {mname:10s} {r['亚型']:22s} OR={r['OR']:.2f} ({r['low']:.2f}-{r['high']:.2f}) p={r['p']:.4f}{sig} n={r['n']}")

res.to_excel(r"D:\投稿\总院数据库\总院数据库\logistic_OR结果.xlsx", index=False)

# ================= 森林图 =================
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes = axes.flatten()
tcolors = {"SIDD样(胰岛素缺乏)": "#d73027", "SIRD/MOD样(肥胖高IR)": "#fc8d59", "MD样(年长温和)": "#74add1"}

for ax, (ykey, yname) in zip(axes, outcomes.items()):
    sub_r = res[res["结局"] == yname]
    ypos = 0.0
    yticks, ylabels = [], []
    for st in show_types:
        for mname, marker, fill in [("M1粗模型", "o", "none"), ("M3完全校正", "s", None)]:
            r = sub_r[(sub_r["亚型"] == st) & (sub_r["模型"] == mname)]
            yticks.append(ypos)
            ylabels.append(f"{st}\n{'粗模型' if mname=='M1粗模型' else '完全校正'}")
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
    ax.set_title(f"{yname}", fontsize=12, fontweight="bold")
    ax.set_xlabel("OR (log尺度, 参照=高糖型)")
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle("初发T2DM四亚型确诊时并发症风险（logistic回归, ●粗模型 ■校正年龄/性别/吸烟/高血压/LDL-C）",
             fontsize=13, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.98])
out = r"D:\投稿\总院数据库\总院数据库\forest_OR.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
print("\nsaved:", out)
