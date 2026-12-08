# -*- coding: utf-8 -*-
"""增量价值分析：
M0 = 12 个基础临床变量
M1 = M0 + OGTT 动态指标（Matsuda/DI/IGI/AUC_I/AUC_C/峰时/峰值倍数）
M2 = M0 + 亚型
M3 = M0 + 动态 + 亚型
指标：表观AUC、bootstrap校正AUC、DeLong检验（vs M0）、IDI、连续NRI（bootstrap 95%CI）
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy import stats as sst

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(42)
BASE = r"D:\投稿\总院数据库\总院数据库"

cc = pd.read_pickle(BASE + r"\_clustered.pkl")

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

# ===== 动态曲线指标 =====
G = d[glu].apply(pd.to_numeric, errors="coerce")
I = d[ins].apply(pd.to_numeric, errors="coerce")
dG30 = G[glu[1]] - G[glu[0]]
dI30 = I[ins[1]] - I[ins[0]]
d["IGI"] = (dI30 / dG30.where(dG30 > 0))
d["lnMatsuda"] = np.log(d["Matsuda"].clip(lower=0.01))
d["lnDI"] = np.log(d["DI"].clip(lower=0.001))
d["lnIGI"] = np.log(d["IGI"].clip(lower=0.001))
d["lnAUC_I"] = np.log(d["AUC_I"].clip(lower=0.01))
d["lnAUC_C"] = np.log(d["AUC_C"].clip(lower=0.01))
tgrid = np.array([0, 30, 60, 120, 180])
d["INS峰时"] = tgrid[I.values.argmax(axis=1)]          # 分钟
peak_mult = I.max(axis=1) / I[ins[0]]
d["ln峰值倍数"] = np.log(peak_mult.clip(lower=0.01))

PRED = ["年龄_c", "男", "BMI_c", "腰围", "HbA1c_c", "FPG",
        "lnHOMA_IR", "lnHOMA_B", "lnTG", "HDL", "吸烟", "高血压"]
DYN  = ["lnMatsuda", "lnDI", "lnIGI", "lnAUC_I", "lnAUC_C", "INS峰时", "ln峰值倍数"]
OUT  = {"脂肪肝": "脂肪肝", "斑块": "颈动脉斑块", "DPN_2条以上": "DPN(≥2条神经)", "糖网": "糖尿病视网膜病变"}

# ===== DeLong（Sun-Xu 快速算法）=====
def compute_midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x)
    T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    T2 = np.empty(N); T2[J] = T
    return T2

def fast_delong(preds, m):
    k = preds.shape[0]; n = preds.shape[1] - m
    pos = preds[:, :m]; neg = preds[:, m:]
    tx = np.apply_along_axis(compute_midrank, 1, pos)
    ty = np.apply_along_axis(compute_midrank, 1, neg)
    tz = np.apply_along_axis(compute_midrank, 1, preds)
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, cov

def delong_p(y, p1, p2):
    order = np.argsort(-y)
    preds = np.vstack([p1, p2])[:, order]
    m = int(y.sum())
    aucs, cov = fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0: return aucs[0], aucs[1], np.nan
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], 2 * sst.norm.sf(abs(z))

# ===== 模型拟合封装 =====
def fit_lasso(X, y):
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    m = LogisticRegressionCV(Cs=20, penalty="l1", solver="liblinear",
                             cv=5, scoring="roc_auc", random_state=42, max_iter=5000)
    m.fit(Xs, y)
    return m, sc

def boot_corrected_auc(X, y, C, B=300):
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    m = LogisticRegression(C=C, penalty="l1", solver="liblinear", max_iter=5000).fit(Xs, y)
    auc_app = roc_auc_score(y, m.predict_proba(Xs)[:, 1])
    opts = []
    for b in range(B):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2: continue
        try:
            mb = LogisticRegression(C=C, penalty="l1", solver="liblinear", max_iter=5000)
            mb.fit(Xs[idx], y[idx])
            opts.append(roc_auc_score(y[idx], mb.predict_proba(Xs[idx])[:, 1])
                        - roc_auc_score(y, mb.predict_proba(Xs)[:, 1]))
        except Exception:
            pass
    return auc_app, auc_app - np.mean(opts)

def idi_nri(y, p_old, p_new):
    e = y == 1; ne = ~e
    idi = (p_new[e].mean() - p_old[e].mean()) - (p_new[ne].mean() - p_old[ne].mean())
    up_e = (p_new[e] > p_old[e]).mean(); dn_e = (p_new[e] < p_old[e]).mean()
    up_ne = (p_new[ne] > p_old[ne]).mean(); dn_ne = (p_new[ne] < p_old[ne]).mean()
    nri = (up_e - dn_e) + (dn_ne - up_ne)
    return idi, nri

def boot_idi_nri(X0, X1, y, C0, C1, B=500):
    """bootstrap CI：重抽样内重拟合（固定C），在 bootstrap 样本上评估"""
    idis, nris = [], []
    sc0 = StandardScaler().fit(X0); sc1 = StandardScaler().fit(X1)
    for b in range(B):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2: continue
        try:
            m0 = LogisticRegression(C=C0, penalty="l1", solver="liblinear", max_iter=5000)
            m1 = LogisticRegression(C=C1, penalty="l1", solver="liblinear", max_iter=5000)
            m0.fit(sc0.transform(X0)[idx], y[idx]); m1.fit(sc1.transform(X1)[idx], y[idx])
            p0 = m0.predict_proba(sc0.transform(X0)[idx])[:, 1]
            p1 = m1.predict_proba(sc1.transform(X1)[idx])[:, 1]
            i_, n_ = idi_nri(y[idx], p0, p1)
            idis.append(i_); nris.append(n_)
        except Exception:
            pass
    return (np.percentile(idis, [2.5, 97.5]), np.percentile(nris, [2.5, 97.5]))

# ===== 主循环 =====
sub_dum = pd.get_dummies(d["亚型"], prefix="亚型").astype(float)
d = pd.concat([d, sub_dum], axis=1)
SUB = list(sub_dum.columns)

rows, comp_rows = [], []
store = {}
for ykey, yname in OUT.items():
    feats_all = PRED + DYN + SUB
    dd = d[feats_all + [ykey]].dropna()
    y = dd[ykey].values.astype(int)
    sets = {"M0_基础": PRED, "M1_基础+动态": PRED + DYN,
            "M2_基础+亚型": PRED + SUB, "M3_基础+动态+亚型": PRED + DYN + SUB}
    res, probs, Cs = {}, {}, {}
    for sname, feats in sets.items():
        X = dd[feats].astype(float).values
        m, sc = fit_lasso(X, y)
        auc_app, auc_cor = boot_corrected_auc(X, y, m.C_[0])
        res[sname] = (auc_app, auc_cor)
        probs[sname] = m.predict_proba(sc.transform(X))[:, 1]
        Cs[sname] = m.C_[0]
        rows.append({"结局": yname, "n": len(y), "事件": int(y.sum()), "模型": sname,
                     "AUC表观": round(auc_app, 3), "AUC校正": round(auc_cor, 3)})
    store[yname] = res
    X0 = dd[PRED].astype(float).values
    for sname in ["M1_基础+动态", "M2_基础+亚型", "M3_基础+动态+亚型"]:
        a_new, a_old, pval = delong_p(y, probs[sname], probs["M0_基础"])
        idi, nri = idi_nri(y, probs["M0_基础"], probs[sname])
        X1 = dd[sets[sname]].astype(float).values
        idi_ci, nri_ci = boot_idi_nri(X0, X1, y, Cs["M0_基础"], Cs[sname])
        comp_rows.append({"结局": yname, "对比": f"{sname} vs M0",
                          "ΔAUC表观": round(a_new - a_old, 3), "DeLong_P": round(pval, 4),
                          "IDI": round(idi, 3), "IDI_95%CI": f"({idi_ci[0]:.3f}, {idi_ci[1]:.3f})",
                          "连续NRI": round(nri, 3), "NRI_95%CI": f"({nri_ci[0]:.3f}, {nri_ci[1]:.3f})"})
    print(f"[完成] {yname}  n={len(y)} 事件={int(y.sum())}")

res_df = pd.DataFrame(rows)
comp_df = pd.DataFrame(comp_rows)
print("\n===== 各模型 AUC =====")
print(res_df.pivot_table(index="结局", columns="模型", values="AUC校正").to_string())
print("\n===== 增量价值（vs M0）=====")
print(comp_df.to_string(index=False))

with pd.ExcelWriter(BASE + r"\增量价值分析.xlsx") as w:
    res_df.to_excel(w, sheet_name="各模型AUC", index=False)
    comp_df.to_excel(w, sheet_name="增量价值_vs_M0", index=False)
pd.to_pickle({"auc": res_df, "comp": comp_df}, BASE + r"\_incremental.pkl")

# ===== 图：校正AUC 分组柱状 =====
fig, ax = plt.subplots(figsize=(10, 5))
labels = list(OUT.values())
mnames = ["M0_基础", "M1_基础+动态", "M2_基础+亚型", "M3_基础+动态+亚型"]
colors = ["#9ecae1", "#fdae6b", "#a1d99b", "#cb181d"]
w = 0.2
pv = res_df.pivot_table(index="结局", columns="模型", values="AUC校正")
for j, mn in enumerate(mnames):
    vals = [pv.loc[l, mn] for l in labels]
    ax.bar(np.arange(len(labels)) + j * w, vals, w, label=mn, color=colors[j])
ax.set_xticks(np.arange(len(labels)) + 1.5 * w)
ax.set_xticklabels(labels)
ax.set_ylim(0.5, 1.0); ax.set_ylabel("bootstrap校正 AUC")
ax.axhline(0.5, color="gray", lw=0.8, ls="--")
ax.legend(frameon=False, fontsize=9)
ax.set_title("增量价值：动态OGTT指标与亚型对并发症预测的提升（校正AUC）", fontsize=12, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(BASE + r"\增量价值_AUC.png", dpi=200, bbox_inches="tight")
print("\nsaved: 增量价值分析.xlsx / 增量价值_AUC.png / _incremental.pkl")
