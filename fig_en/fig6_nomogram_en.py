# -*- coding: utf-8 -*-
"""Fig 6 EN: nomogram for carotid plaque risk (age + BMI + HDL-C)"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cc = pd.read_pickle('_clustered.pkl')
c_hdl = [c for c in cc.columns if c.startswith("【HDL-C】")][0]
d = cc.copy()
d["HDL"] = pd.to_numeric(d[c_hdl], errors="coerce")

sel = ["年龄_c", "BMI_c", "HDL"]
dd = d[sel + ["斑块"]].dropna()
X = sm.add_constant(dd[sel].astype(float))
y = dd["斑块"].values.astype(int)
fit = sm.Logit(y, X).fit(disp=0)
beta0 = fit.params["const"]
betas = fit.params.drop("const")

rng = {s: (dd[s].quantile(0.025), dd[s].quantile(0.975)) for s in sel}
span = {s: abs(betas[s]) * (rng[s][1] - rng[s][0]) for s in sel}
span_max = max(span.values())

def pts(s, v):
    contrib_lo = min(betas[s] * rng[s][0], betas[s] * rng[s][1])
    return (betas[s] * v - contrib_lo) / span_max * 100

max_pts = {s: pts(s, rng[s][1] if betas[s] > 0 else rng[s][0]) for s in sel}
tot_max = sum(max_pts.values())
tot_max = int(np.ceil(tot_max / 25.0)) * 25  # 向上取整到25的倍数

fig, ax = plt.subplots(figsize=(12, 5.2))
ax.set_xlim(-3.6, 10.4); ax.axis("off")
X0, X1 = 0, 10

def x_of_pts(p):
    # 全图统一用总分尺度: 0..tot_max 映射到 X0..X1
    return X0 + (X1 - X0) * p / tot_max

rows = [("Points", "points")]
for s in sel:
    rows.append((s, "var"))
rows.append(("Total points", "total"))
rows.append(("Carotid plaque risk", "risk"))

n = len(rows)
ax.set_ylim(-n - 0.3, 0.8)
ylabels = {"年龄_c": "Age (years)", "BMI_c": "BMI (kg/m²)", "HDL": "HDL-C (mmol/L)"}

for i, (name, kind) in enumerate(rows):
    yp = -i
    ax.text(-0.15, yp, ylabels.get(name, name), ha="right", va="center", fontsize=11, fontweight="bold")
    if kind == "points":
        ax.plot([x_of_pts(0), x_of_pts(100)], [yp, yp], color="black", lw=1)
        for v in range(0, 101, 10):
            ax.plot([x_of_pts(v)] * 2, [yp, yp + 0.13], color="black", lw=0.8)
            ax.text(x_of_pts(v), yp + 0.28, str(v), ha="center", fontsize=8)
    elif kind == "var":
        s = name
        lo, hi = rng[s]
        p_lo, p_hi = pts(s, lo), pts(s, hi)
        ax.plot([x_of_pts(p_lo), x_of_pts(p_hi)], [yp, yp], color="black", lw=1)
        # 整齐刻度（等数字步长），仅取落在变量取值范围内的
        tick_map = {"年龄_c": [30, 40, 50, 60, 70],
                    "BMI_c": [36, 32, 28, 24],
                    "HDL": [0.6, 0.9, 1.2, 1.5, 1.8]}
        ticks = [v for v in tick_map[s] if lo - 1e-9 <= v <= hi + 1e-9]
        for v in ticks:
            pv = pts(s, v)
            ax.plot([x_of_pts(pv)] * 2, [yp, yp + 0.13], color="black", lw=0.8)
            lab = f"{v:.1f}" if (s == "HDL") else f"{v:.0f}"
            ax.text(x_of_pts(pv), yp + 0.28, lab, ha="center", fontsize=8)
    elif kind == "total":
        ax.plot([x_of_pts(0), x_of_pts(tot_max)], [yp, yp], color="black", lw=1)
        step = 25 if tot_max < 200 else 50
        for v in range(0, int(tot_max) + 1, step):
            ax.plot([x_of_pts(v)] * 2, [yp, yp + 0.13], color="black", lw=0.8)
            ax.text(x_of_pts(v), yp + 0.28, str(v), ha="center", fontsize=8)
    elif kind == "risk":
        const_off = beta0 + sum(min(betas[s] * rng[s][0], betas[s] * rng[s][1]) for s in sel)
        def tp_of_prob(p):
            lp = np.log(p / (1 - p))
            return (lp - const_off) * 100 / span_max
        probs = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        tps = [tp_of_prob(p) for p in probs]
        # 风险轴贯穿整个总分轴（0..tot_max），刻度只标落在范围内的概率
        ax.plot([x_of_pts(0), x_of_pts(tot_max)], [yp, yp], color="black", lw=1)
        for p, tp in zip(probs, tps):
            if 0 <= tp <= tot_max:
                ax.plot([x_of_pts(tp)] * 2, [yp, yp + 0.13], color="black", lw=0.8)
                ax.text(x_of_pts(tp), yp + 0.28, f"{p:.2f}", ha="center", fontsize=8)

ax.set_title("Nomogram: carotid plaque risk in newly diagnosed T2DM "
             "(age + BMI + HDL-C, corrected AUC = 0.81)\n"
             "Internally developed; not externally validated",
             fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig('fig6_nomogram_EN.png', dpi=300, bbox_inches='tight')
print("saved: fig6_nomogram_EN.png")