# -*- coding: utf-8 -*-
"""加料②：中介分析(g-computation自然效应) + RCS剂量反应"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from patsy import dmatrix

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(42)

cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
d = cc.copy()
d["SIRD"] = (d["亚型"] == "SIRD/MOD样(肥胖高IR)").astype(int)
d["MD"] = (d["亚型"] == "MD样(年长温和)").astype(int)

# ================= 1. 中介分析 =================
# X=亚型(对比高糖型参照) → M=脂肪肝 → Y=斑块 / DPN(≥2)
# g-computation: E[Y(x,M(x))] = Σ_m P(M=m|x,C) P(Y=1|x,M=m,C)
def mediation(dd, xcol, ycol, B=500):
    dd = dd.dropna(subset=[xcol, "脂肪肝", ycol, "年龄_c", "男"]).copy()
    m_mod = smf.logit(f"脂肪肝 ~ {xcol} + 年龄_c + 男", data=dd).fit(disp=0)
    y_mod = smf.logit(f"Q('{ycol}') ~ {xcol} + 脂肪肝 + 年龄_c + 男", data=dd).fit(disp=0)

    def effects(m_m, y_m, data):
        out = {}
        for x0, x1 in [(0, 1)]:
            d0 = data.copy(); d0[xcol] = 0
            d1 = data.copy(); d1[xcol] = 1
            pm1_0 = m_m.predict(d0); pm1_1 = m_m.predict(d1)  # P(M=1|X,C)
            def Ey(dx, pm1):
                # E[Y] = P(M=1)*P(Y|X,M=1) + P(M=0)*P(Y|X,M=0)
                dm1 = dx.copy(); dm1["脂肪肝"] = 1
                dm0 = dx.copy(); dm0["脂肪肝"] = 0
                return (pm1 * y_m.predict(dm1) + (1 - pm1) * y_m.predict(dm0)).mean()
            E11 = Ey(d1, pm1_1)   # X=1, M自然取M(1)
            E00 = Ey(d0, pm1_0)
            E10 = Ey(d1, pm1_0)   # X=1, M取M(0)（交叉世界）
            out = {"TE": E11 - E00, "NIE": E11 - E10, "NDE": E10 - E00}
        return out

    def boot(data):
        idx = rng.integers(0, len(data), len(data))
        b = data.iloc[idx]
        try:
            mm = smf.logit(f"脂肪肝 ~ {xcol} + 年龄_c + 男", data=b).fit(disp=0)
            ym = smf.logit(f"Q('{ycol}') ~ {xcol} + 脂肪肝 + 年龄_c + 男", data=b).fit(disp=0)
            return effects(mm, ym, b)
        except Exception:
            return None

    est = effects(m_mod, y_mod, dd)
    boots = [b for b in (boot(dd) for _ in range(B)) if b is not None]
    res = {}
    for k in ["TE", "NIE", "NDE"]:
        arr = [b[k] for b in boots]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        res[k] = (est[k], lo, hi)
    res["介导比例"] = est["NIE"] / est["TE"] if abs(est["TE"]) > 1e-9 else np.nan
    res["n"] = len(dd)
    return res

print("===== 中介分析（风险差尺度，校正年龄+性别，bootstrap 500）=====")
med_rows = {}
for xcol, xname in [("SIRD", "SIRD/MOD样 vs 高糖型"), ("MD", "MD样 vs 高糖型")]:
    dsub = d[d["亚型"].isin(["高糖型(β相对不足)",
                            "SIRD/MOD样(肥胖高IR)" if xcol == "SIRD" else "MD样(年长温和)"])]
    for ycol, yname in [("斑块", "颈动脉斑块"), ("DPN_2条以上", "DPN(≥2条)")]:
        r = mediation(dsub, xcol, ycol)
        key = f"{xname} → 脂肪肝 → {yname}"
        med_rows[key] = {
            "n": r["n"],
            "总效应TE": f"{r['TE'][0]:.3f} ({r['TE'][1]:.3f}, {r['TE'][2]:.3f})",
            "自然间接NIE": f"{r['NIE'][0]:.3f} ({r['NIE'][1]:.3f}, {r['NIE'][2]:.3f})",
            "自然直接NDE": f"{r['NDE'][0]:.3f} ({r['NDE'][1]:.3f}, {r['NDE'][2]:.3f})",
            "介导比例": f"{r['介导比例']*100:.0f}%" if pd.notna(r['介导比例']) else "—",
        }
        print(key, med_rows[key])
med_df = pd.DataFrame(med_rows).T
med_df.to_excel(r"D:\投稿\总院数据库\总院数据库\中介分析结果.xlsx")

# ================= 2. RCS 剂量反应 =================
exposures = {"HOMA_IR": "HOMA-IR", "Matsuda": "Matsuda指数", "HbA1c_c": "HbA1c(%)", "BMI_c": "BMI(kg/m²)"}
# 糖网事件仅28例，RCS检验效能不足，不入图
outcomes = {"脂肪肝": "脂肪肝", "斑块": "颈动脉斑块", "DPN_2条以上": "DPN(≥2条神经)"}

fig, axes = plt.subplots(4, 3, figsize=(13, 13))
rcs_p = {}
for i, (xcol, xname) in enumerate(exposures.items()):
    for j, (ycol, yname) in enumerate(outcomes.items()):
        ax = axes[i, j]
        dd = d[[xcol, ycol, "年龄_c", "男"]].dropna()
        x = dd[xcol].values
        # 缩尾
        lo, hi = np.percentile(x, [1, 99])
        dd = dd[(dd[xcol] >= lo) & (dd[xcol] <= hi)]
        # RCS (4节点) + 年龄性别校正
        Xs = dmatrix(f"cr({xcol}, df=3)", data=dd, return_type="dataframe")
        Xs_full = pd.concat([Xs.reset_index(drop=True),
                             dd[["年龄_c", "男"]].reset_index(drop=True)], axis=1)
        fit = sm.Logit(dd[ycol].values, sm.add_constant(Xs_full)).fit(disp=0)
        # 非线性检验：线性模型对比
        Xl_full = pd.concat([dd[[xcol]].reset_index(drop=True),
                             dd[["年龄_c", "男"]].reset_index(drop=True)], axis=1)
        fit_l = sm.Logit(dd[ycol].values, sm.add_constant(Xl_full)).fit(disp=0)
        lr = 2 * (fit.llf - fit_l.llf)
        from scipy import stats as st
        p_nonlin = 1 - st.chi2.cdf(lr, fit.df_model - fit_l.df_model)
        rcs_p[(xname, yname)] = p_nonlin
        # 预测曲线（年龄性别固定于均值/参照，节点与原始设计一致）
        from patsy import build_design_matrices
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
        # 底部rug图（数据点位置）
        ax.plot(dd[xcol], np.full(len(dd), -0.04), "|", color="gray", ms=3, alpha=0.35, clip_on=False)
        ax.set_ylim(0, 1.0)
        star = "*" if p_nonlin < 0.05 else ""
        ax.set_title(f"{yname} ~ {xname}\nP非线性={p_nonlin:.3f}{star}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 3: ax.set_xlabel(xname, fontsize=9)
        if j == 0: ax.set_ylabel("预测概率", fontsize=9)

fig.suptitle("OGTT表型指标与确诊时并发症的剂量反应关系（RCS, 校正年龄+性别, 灰色=分布密度）",
             fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(r"D:\投稿\总院数据库\总院数据库\rcs_doseresponse.png", dpi=180, bbox_inches="tight")
print("\nsaved: rcs_doseresponse.png")
print("\n非线性检验p值矩阵:")
pm = pd.DataFrame(rcs_p, index=["P"]).T.unstack()
print(pm.round(4).to_string())
