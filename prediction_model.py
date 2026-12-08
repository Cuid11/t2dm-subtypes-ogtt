# -*- coding: utf-8 -*-
"""加料①：并发症预测模型 LASSO + bootstrap校正AUC + 校准曲线 + DCA + 列线图"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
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
PRED_CN = {"年龄_c": "年龄", "男": "男性", "BMI_c": "BMI", "腰围": "腰围", "HbA1c_c": "HbA1c",
           "FPG": "空腹血糖", "lnHOMA_IR": "lnHOMA-IR", "lnHOMA_B": "lnHOMA-β",
           "lnTG": "lnTG", "HDL": "HDL-C", "吸烟": "吸烟", "高血压": "高血压史"}

OUT = {"脂肪肝": "脂肪肝", "斑块": "颈动脉斑块", "DPN_2条以上": "DPN(≥2条神经)", "糖网": "糖尿病视网膜病变"}

cv = StratifiedKFold(5, shuffle=True, random_state=42)
summary = {}
models = {}

for ykey, yname in OUT.items():
    dd = d[PRED + [ykey]].dropna()
    X = dd[PRED].values; y = dd[ykey].values.astype(int)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # LASSO (L1) with CV-selected C
    lasso = LogisticRegressionCV(Cs=20, penalty="l1", solver="liblinear",
                                 cv=5, scoring="roc_auc", random_state=42, max_iter=5000)
    lasso.fit(Xs, y)
    p_app = lasso.predict_proba(Xs)[:, 1]
    auc_app = roc_auc_score(y, p_app)

    # bootstrap 乐观校正 (B=300)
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

    # 模型比较（5折CV AUC）
    full_cv = cross_val_score(LogisticRegression(max_iter=5000), Xs, y, cv=cv, scoring="roc_auc").mean()
    rf_cv = cross_val_score(RandomForestClassifier(400, random_state=42), Xs, y, cv=cv, scoring="roc_auc").mean()
    las_cv = cross_val_score(LogisticRegression(C=lasso.C_[0], penalty="l1", solver="liblinear", max_iter=5000),
                             Xs, y, cv=cv, scoring="roc_auc").mean()

    coef = pd.Series(lasso.coef_[0], index=PRED)
    sel = coef[coef != 0].index.tolist()
    summary[yname] = {"n": len(y), "事件": int(y.sum()), "事件率": f"{y.mean()*100:.0f}%",
                      "AUC表观": round(auc_app, 3), "AUC校正": round(auc_cor, 3),
                      "LASSO_CV": round(las_cv, 3), "全变量CV": round(full_cv, 3), "RF_CV": round(rf_cv, 3),
                      "入选变量": ",".join(PRED_CN[s] for s in sel)}
    models[yname] = (dd, X, y, Xs, lasso, scaler, p_app, sel)

    # 用入选变量重拟合非惩罚logistic（供校准/列线图）
    if sel:
        Xr = sm.add_constant(dd[sel].astype(float))
        fit_r = sm.Logit(y, Xr).fit(disp=0)
        models[yname] = (dd, X, y, Xs, lasso, scaler, fit_r.predict(Xr).values, sel, fit_r)

print("===== 预测模型汇总 =====")
res = pd.DataFrame(summary).T
print(res.to_string())
res.to_excel(r"D:\投稿\总院数据库\总院数据库\预测模型汇总.xlsx")

# ============ 图：校准曲线(上) + DCA(下) ============
fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
for j, (ykey, yname) in enumerate(OUT.items()):
    dd, X, y, Xs, lasso, scaler, p_hat, sel = models[yname][:8]
    # 校准（10分位箱）
    axc = axes[0, j]
    df_cal = pd.DataFrame({"p": p_hat, "y": y})
    df_cal["bin"] = pd.qcut(df_cal["p"], 10, duplicates="drop")
    cal = df_cal.groupby("bin", observed=True).agg(pm=("p", "mean"), ym=("y", "mean"))
    axc.plot([0, 1], [0, 1], "k--", lw=1, label="理想")
    axc.plot(cal["pm"], cal["ym"], "o-", color="#084594", label="模型(表观)")
    axc.set_xlabel("预测概率"); axc.set_ylabel("实际患病率")
    axc.set_title(f"{yname}\nAUC校正={summary[yname]['AUC校正']:.2f}", fontsize=11, fontweight="bold")
    axc.legend(frameon=False, fontsize=8, loc="upper left")
    axc.spines[["top", "right"]].set_visible(False)
    # DCA
    axd = axes[1, j]
    ths = np.linspace(0.05, 0.85, 60)
    nb_model, nb_all = [], []
    n = len(y); prev = y.mean()
    for t in ths:
        pred_pos = p_hat >= t
        tp = ((pred_pos) & (y == 1)).sum(); fp = ((pred_pos) & (y == 0)).sum()
        nb_model.append(tp / n - fp / n * t / (1 - t))
        nb_all.append(prev - (1 - prev) * t / (1 - t))
    axd.plot(ths, nb_model, color="#084594", lw=1.8, label="模型")
    axd.plot(ths, nb_all, color="#cb181d", lw=1.4, label="全部筛查")
    axd.axhline(0, color="gray", lw=1.2, label="都不筛查")
    axd.set_xlabel("阈值概率"); axd.set_ylabel("净获益")
    axd.set_ylim(-0.15, max(0.45, prev))
    axd.legend(frameon=False, fontsize=8)
    axd.spines[["top", "right"]].set_visible(False)

fig.suptitle("初发T2DM确诊时并发症预测模型（LASSO-logistic，n=339队列）", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(r"D:\投稿\总院数据库\总院数据库\model_cal_dca.png", dpi=200, bbox_inches="tight")
print("saved: model_cal_dca.png")

# ============ 列线图：选校正AUC最高的结局 ============
best = max(summary, key=lambda k: summary[k]["AUC校正"])
dd, X, y, Xs, lasso, scaler, p_hat, sel, fit_r = models[best]
print(f"\n列线图结局: {best}  入选变量: {[PRED_CN[s] for s in sel]}")

params = fit_r.params.drop("const")
betas = params.values
ranges = {s: (dd[s].min(), dd[s].max()) for s in sel}
# 每个变量的最大贡献跨度 → 归一到100分
spans = {s: abs(params[s]) * (dd[s].quantile(0.975) - dd[s].quantile(0.025)) for s in sel}
max_span = max(spans.values())
unit = 100 / max_span  # 每单位β跨度对应的分值

fig2, ax = plt.subplots(figsize=(12, 2 + 1.15 * len(sel)))
n_rows = len(sel) + 3
# 顶部 Points 轴
ax.set_xlim(0, 10); ax.set_ylim(-n_rows, 1.2); ax.axis("off")

def draw_axis(ypos, label, ticks_vals, tick_labels, x_from_val, title=None):
    ax.plot([0, 10], [ypos, ypos], color="black", lw=1)
    for v, lab in zip(ticks_vals, tick_labels):
        xv = x_from_val(v)
        ax.plot([xv / 10 * 10, xv / 10 * 10], [ypos, ypos + 0.12], color="black", lw=0.8)
        ax.text(xv, ypos + 0.25, str(lab), ha="center", fontsize=8)
    ax.text(-0.15, ypos, label, ha="right", va="center", fontsize=10, fontweight="bold")

# Points 轴 (0-100)
draw_axis(0, "分值 Points", np.arange(0, 101, 10), [str(i) for i in range(0, 101, 10)], lambda v: v / 10)

for i, s in enumerate(sel):
    yp = -(i + 1)
    lo, hi = dd[s].quantile(0.025), dd[s].quantile(0.975)
    # 变量取值 → 分值: points = |β|*(val - ref) * unit  (ref = 中位)
    ref = dd[s].median()
    vals = np.linspace(lo, hi, 6)
    def xmap(v, s=s, ref=ref):
        pts = abs(params[s]) * (v - ref) * unit + 50
        return np.clip(pts / 10, 0, 10)
    labs = [f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}" for v in vals]
    if s == "男":
        vals = np.array([0, 1]); labs = ["女", "男"]
    draw_axis(yp, PRED_CN[s], vals, labs, xmap)

# Total Points 轴
yp_tot = -(len(sel) + 1)
draw_axis(yp_tot, "总分", np.arange(0, 301, 50), [str(i) for i in range(0, 301, 50)], lambda v: v / 30)

# 风险轴：总分 → 概率 (经线性预测器换算)
yp_risk = -(len(sel) + 2)
lp_center = fit_r.params["const"] + sum(params[s] * dd[s].median() for s in sel)
def risk_xmap(p):
    # 概率 → 总分的映射反解：lp = const' + Σβx, 总分 = 50*len + (lp - lp_center)*unit... 简化用线性近似
    lp = np.log(p / (1 - p))
    tot = 50 * len(sel) / 2 + (lp - lp_center) * unit * np.sign(1)
    return np.clip(tot / 30, 0, 10)
probs = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
draw_axis(yp_risk, f"{best}风险", probs, [f"{p:.2f}" for p in probs], risk_xmap)

ax.set_title(f"列线图：{best}预测模型（校正AUC={summary[best]['AUC校正']:.2f}）", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(r"D:\投稿\总院数据库\总院数据库\nomogram.png", dpi=200, bbox_inches="tight")
print("saved: nomogram.png")
