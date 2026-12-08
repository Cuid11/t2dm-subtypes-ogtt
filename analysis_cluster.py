# -*- coding: utf-8 -*-
"""
主攻①正式分析脚本 v1
清洗规则 + 表型指标 + Ahlqvist式聚类(4型) + 亚型并发症谱
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)

df = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_full_dm.pkl")

# ==== 初发定义（2026-11-30 定稿）：DM病程 ≤ 1 个月 ====
c_bc = [c for c in df.columns if "DM病程" in c][0]
c_dm = [c for c in df.columns if c.startswith("【糖尿病】")][0]
c_fa = [c for c in df.columns if "初发DM" in c][0]
dur  = pd.to_numeric(df[c_bc], errors="coerce")
dm1  = pd.to_numeric(df[c_dm], errors="coerce")
fa1  = pd.to_numeric(df[c_fa], errors="coerce")

sub = df[(dur <= 1) & (dm1 == 1)].copy()
print(f"病程≤1月 & 糖尿病=1: n={len(sub)}")
print(f"  其中 初发DM标记=1: {(fa1[(dur<=1)&(dm1==1)]==1).sum()}, 标记=0或缺失: {(fa1[(dur<=1)&(dm1==1)]!=1).sum()}")
print(f"  对照: 初发DM标记=1 总数: {(fa1==1).sum()}, 其中病程≤1月: {((fa1==1)&(dur<=1)).sum()}, 病程>1月: {((fa1==1)&(dur>1)).sum()}, 病程缺失: {((fa1==1)&dur.isna()).sum()}")

glu = [c for c in df.columns if c.startswith("【OGTT】")]
ins = [c for c in df.columns if c.startswith("【胰岛素】") and "INS" in c]
cp  = [c for c in df.columns if c.startswith("【C肽】")]
c_age = [c for c in df.columns if c.startswith("【年龄】")][0]
c_sex = [c for c in df.columns if c.startswith("【性别】")][0]
c_bmi = [c for c in df.columns if c.startswith("【BMI】")][0]
c_h   = [c for c in df.columns if c.startswith("【身高】")][0]
c_w   = [c for c in df.columns if c.startswith("【体重】")][0]
c_hb  = [c for c in df.columns if c.startswith("【HbA1c】")][0]
c_ab  = [c for c in df.columns if "DM抗体" in c][0]

# ================= 1. 清洗规则 =================
def clean(frame):
    a = frame.copy()
    for c in glu + ins + cp:
        a[c] = pd.to_numeric(a[c], errors="coerce")
    # 血糖: ≤0 或 >33.3 mmol/L 视为错误
    for c in glu:
        a.loc[(a[c] <= 0) | (a[c] > 33.3), c] = np.nan
    # 胰岛素: ≤0 或 >600 mU/L 视为错误(OGTT生理上限)
    for c in ins:
        a.loc[(a[c] <= 0) | (a[c] > 600), c] = np.nan
    # C肽: ≤0 或 >20 ng/mL 视为错误
    for c in cp:
        a.loc[(a[c] <= 0) | (a[c] > 20), c] = np.nan
    # HbA1c: <4 且 >0 视为小数录入 → ×100；≤0 或 >20 视为错误
    hb = pd.to_numeric(a[c_hb], errors="coerce")
    hb = hb.where(~((hb < 4) & (hb > 0)), hb * 100)
    hb = hb.where((hb >= 4) & (hb <= 20))
    a["HbA1c_c"] = hb
    # BMI: <14 或 >50 时用身高体重重算，仍超界则缺失
    bmi = pd.to_numeric(a[c_bmi], errors="coerce")
    h = pd.to_numeric(a[c_h], errors="coerce") / 100
    w = pd.to_numeric(a[c_w], errors="coerce")
    bmi_fix = w / h ** 2
    bad = (bmi < 14) | (bmi > 50) | bmi.isna()
    bmi = bmi.where(~bad, bmi_fix)
    bmi = bmi.where((bmi >= 14) & (bmi <= 50))
    a["BMI_c"] = bmi
    a["年龄_c"] = pd.to_numeric(a[c_age], errors="coerce")
    a["男"] = (pd.to_numeric(a[c_sex], errors="coerce") == 1).astype(float)
    return a

a = clean(sub)

# ================= 2. OGTT完整 + 表型指标 =================
mask = a[glu + ins + cp].notna().all(axis=1)
a = a[mask].copy()
print(f"清洗后分析集(初发DM & OGTT五点全套): n={len(a)}")

G, I, C = a[glu], a[ins], a[cp]
t = np.array([0, 30, 60, 120, 180])
fpg, fins = G[glu[0]], I[ins[0]]

a["HOMA_IR"] = fpg * fins / 22.5
a["HOMA_B"] = 20 * fins / (fpg - 3.5)
a.loc[fpg <= 3.5, "HOMA_B"] = np.nan
meanG = G.mean(axis=1); meanI = I.mean(axis=1)
# Matsuda = 10000 / sqrt(FPG*FINS*meanG*meanI)
a["Matsuda"] = 10000 / np.sqrt(fpg * fins * meanG * meanI)
a["AUC_G"] = np.trapezoid(G.values, t, axis=1) / 180
a["AUC_I"] = np.trapezoid(I.values, t, axis=1) / 180
a["AUC_C"] = np.trapezoid(C.values, t, axis=1) / 180
# 处置指数 DI = (ΔI30/ΔG30) / HOMA-IR
dI = I[ins[1]] - I[ins[0]]; dG = G[glu[1]] - G[glu[0]]
ratio = dI / dG.where(dG > 0)
a["DI"] = ratio / a["HOMA_IR"]

# GADA阳性 → 排除(SAID不适合纳入T2DM分型)
ab = pd.to_numeric(a[c_ab], errors="coerce")
print(f"DM抗体记录: {(ab.notna()).sum()}, GADA阳性: {(ab==1).sum()}, 其他阳性: {(ab==2).sum()}")
a["GADA阳"] = (ab == 1)

# ================= 3. 并发症结局 =================
c_sens  = [c for c in df.columns if c.startswith("【感觉神经】")][0]
c_motor = [c for c in df.columns if c.startswith("【运动神经】")][0]
c_emg   = [c for c in df.columns if c.startswith("【肌电图】")][0]
c_plaq  = [c for c in df.columns if c.startswith("【斑块数】")][0]
c_fat   = [c for c in df.columns if c.startswith("【脂肪肝】")][0]
c_dr    = [c for c in df.columns if c.startswith("【糖网分级】")][0]

for c in [c_sens, c_motor, c_emg, c_plaq, c_fat, c_dr]:
    a[c] = pd.to_numeric(a[c], errors="coerce")

a["DPN"] = ((a[c_sens]==1)|(a[c_motor]==1)|(a[c_emg]>0)).astype(float)
a.loc[a[[c_sens,c_motor,c_emg]].isna().all(axis=1), "DPN"] = np.nan
a["DPN_2条以上"] = np.where(a[c_emg].isna(), np.nan, (a[c_emg]>=2).astype(float))
a["斑块"] = np.where(a[c_plaq].isna(), np.nan, (a[c_plaq]>0).astype(float))
a["脂肪肝"] = np.where(a[c_fat].isna(), np.nan, (a[c_fat]==1).astype(float))
a["糖网"] = np.where(a[c_dr].isna(), np.nan, (a[c_dr]>0).astype(float))

# ================= 4. 聚类分型 =================
feats_raw = ["年龄_c", "BMI_c", "HbA1c_c", "HOMA_IR", "HOMA_B"]
cc = a.dropna(subset=feats_raw).copy()
# 排除GADA阳性
n_gada = (cc["GADA阳"]).sum()
cc = cc[~cc["GADA阳"]]
print(f"\n聚类样本(5指标完整 & 非GADA阳性): n={len(cc)}  (排除GADA+ {int(n_gada)}例)")

# HOMA指标右偏严重 → log转换 + 1%/99%缩尾，避免极端值绑架聚类
for c in ["HOMA_IR", "HOMA_B"]:
    lo, hi = cc[c].quantile(0.01), cc[c].quantile(0.99)
    cc[c] = cc[c].clip(lo, hi)
    cc["ln" + c] = np.log(cc[c])

feats = ["年龄_c", "BMI_c", "HbA1c_c", "lnHOMA_IR", "lnHOMA_B"]
X = StandardScaler().fit_transform(cc[feats])
km = KMeans(n_clusters=4, n_init=50, random_state=42).fit(X)
cc["cluster"] = km.labels_

prof = cc.groupby("cluster")[feats_raw].mean()
print("\n--- 4类原始均值(缩尾后) ---")
print(prof.round(2).to_string())
print("\n类大小:", cc["cluster"].value_counts().sort_index().to_dict())

# 按Ahlqvist签名规则重命名:
# SIDD=HOMA_B最低(严重胰岛素缺乏); SIRD/MOD=BMI最高(肥胖高IR); MD=年龄最大(年长温和); 其余=高糖型
def label_clusters(prof):
    labels = {}
    rest = set(prof.index)
    sidd = prof["HOMA_B"].idxmin();  labels[sidd] = "SIDD样(胰岛素缺乏)"; rest.discard(sidd)
    mod  = prof.loc[list(rest), "BMI_c"].idxmax();  labels[mod] = "SIRD/MOD样(肥胖高IR)"; rest.discard(mod)
    md   = prof.loc[list(rest), "年龄_c"].idxmax(); labels[md] = "MD样(年长温和)"; rest.discard(md)
    labels[list(rest)[0]] = "高糖型(β相对不足)"
    return labels

lab = label_clusters(prof)
cc["亚型"] = cc["cluster"].map(lab)
order = ["SIDD样(胰岛素缺乏)", "SIRD/MOD样(肥胖高IR)", "高糖型(β相对不足)", "MD样(年长温和)"]

print("\n--- 亚型画像 ---")
tab = cc.groupby("亚型")[feats].mean().reindex(order)
tab["n"] = cc["亚型"].value_counts().reindex(order)
tab["男%"] = cc.groupby("亚型")["男"].mean().reindex(order)*100
print(tab.round(2).to_string())

# ================= 5. 亚型 × 并发症 =================
comps = {"DPN":"DPN", "DPN_2条以上":"DPN(≥2条神经)", "斑块":"颈动脉斑块", "脂肪肝":"脂肪肝", "糖网":"糖网"}
print("\n--- 亚型 × 并发症患病率 ---")
rows = {}
for cl in order:
    g = cc[cc["亚型"]==cl]
    r = {"n": len(g)}
    for k, name in comps.items():
        v = g[k].dropna()
        r[name] = f"{v.mean()*100:.0f}% ({int(v.sum())}/{len(v)})"
    rows[cl] = r
res = pd.DataFrame(rows).T
print(res.to_string())

print("\n--- 卡方检验 p 值 ---")
for k, name in comps.items():
    tabx = pd.crosstab(cc["亚型"], cc[k])
    if tabx.shape[1] == 2:
        p = stats.chi2_contingency(tabx)[1]
        print(f"{name}: p={p:.4f}")

cc.to_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
a.to_pickle(r"D:\投稿\总院数据库\总院数据库\_analysis_clean.pkl")
print("\n[done]")
