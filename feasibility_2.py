# -*- coding: utf-8 -*-
"""表型分组预览：HOMA-IR / HOMA-β / 胰岛素曲线 × 并发症"""
import pandas as pd
import numpy as np

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)

df = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_full_dm.pkl")
sub = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_sub_fa_dm.pkl")

glu = [c for c in df.columns if c.startswith("【OGTT】")]
ins = [c for c in df.columns if c.startswith("【胰岛素】") and "INS" in c]
cp  = [c for c in df.columns if c.startswith("【C肽】")]

def num(frame, c):
    return pd.to_numeric(frame[c], errors="coerce")

# --- 数值合理性检查（确认单位）---
print("--- 值域检查（全库）---")
for c in glu[:1] + glu[3:4] + ins[:1] + cp[:1]:
    v = num(df, c)
    print(f"{c}: median={v.median()}, p1={v.quantile(.01)}, p99={v.quantile(.99)}, max={v.max()}")

# 分析集：初发DM & OGTT五点全套
mask = (sub[glu].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        & sub[ins].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        & sub[cp].apply(pd.to_numeric, errors="coerce").notna().all(axis=1))
a = sub[mask].copy()
print(f"\n分析集（初发DM & OGTT全套）n={len(a)}")

G = a[glu].apply(pd.to_numeric, errors="coerce")
I = a[ins].apply(pd.to_numeric, errors="coerce")

# 清除明显不合理的值（0或负值）
for c in glu: G.loc[G[c] <= 0, c] = np.nan
for c in ins: I.loc[I[c] <= 0, c] = np.nan

# --- HOMA 指标 ---
fpg, fins = G[glu[0]], I[ins[0]]
a["HOMA_IR"] = fpg * fins / 22.5
a["HOMA_B"]  = 20 * fins / (fpg - 3.5)
a.loc[fpg <= 3.5, "HOMA_B"] = np.nan

# 曲线下面积（梯形法, 时间 0/30/60/120/180 分钟）
t = np.array([0, 30, 60, 120, 180])
a["AUC_G"] = np.trapezoid(G.values, t, axis=1) / 180
a["AUC_I"] = np.trapezoid(I.values, t, axis=1) / 180

# 胰岛素峰值时间 & 曲线形态
peak_idx = I.values.argmax(axis=1)
a["INS峰时间"] = t[peak_idx]
a["峰值倍数"] = I.max(axis=1) / fins
a["延迟峰值"] = (a["INS峰时间"] >= 120).astype(int)   # 峰值在120或180分

# --- 并发症结局 ---
c_sens  = [c for c in df.columns if c.startswith("【感觉神经】")][0]
c_motor = [c for c in df.columns if c.startswith("【运动神经】")][0]
c_emg   = [c for c in df.columns if c.startswith("【肌电图】")][0]
c_plaq  = [c for c in df.columns if c.startswith("【斑块数】")][0]
c_fat   = [c for c in df.columns if c.startswith("【脂肪肝】")][0]
c_dr    = [c for c in df.columns if c.startswith("【糖网分级】")][0]

sens_v, motor_v, emg_v = num(a, c_sens), num(a, c_motor), num(a, c_emg)
a["DPN"] = ((sens_v == 1) | (motor_v == 1) | (emg_v > 0)).astype("float")
a.loc[sens_v.isna() & motor_v.isna() & emg_v.isna(), "DPN"] = np.nan
plaq_v = num(a, c_plaq)
a["斑块"] = np.where(plaq_v.isna(), np.nan, (plaq_v > 0).astype(float))
fat_v = num(a, c_fat)
a["脂肪肝"] = np.where(fat_v.isna(), np.nan, (fat_v == 1).astype(float))
dr_v = num(a, c_dr)
a["糖网"] = np.where(dr_v.isna(), np.nan, (dr_v > 0).astype(float))
a["任一并发症"] = np.where(
    a[["DPN","斑块","脂肪肝","糖网"]].notna().any(axis=1),
    (a[["DPN","斑块","脂肪肝","糖网"]] == 1).any(axis=1).astype(float), np.nan)

# --- 基线 ---
c_age = [c for c in df.columns if c.startswith("【年龄】")][0]
c_sex = [c for c in df.columns if c.startswith("【性别】")][0]
c_bmi = [c for c in df.columns if c.startswith("【BMI】")][0]
c_hb  = [c for c in df.columns if c.startswith("【HbA1c】")][0]
age, sex, bmi, hb = num(a, c_age), num(a, c_sex), num(a, c_bmi), num(a, c_hb)

print("\n--- 分析集基线 ---")
print(f"年龄: {age.mean():.1f}±{age.std():.1f}  男: {(sex==1).sum()} ({(sex==1).mean()*100:.1f}%)")
print(f"BMI: {bmi.mean():.1f}±{bmi.std():.1f}  HbA1c: {hb.mean():.1f}±{hb.std():.1f}")

print("\n--- 表型指标分布 ---")
for c in ["HOMA_IR","HOMA_B","AUC_G","AUC_I","峰值倍数"]:
    v = a[c]
    print(f"{c}: median={v.median():.2f}  IQR=({v.quantile(.25):.2f}, {v.quantile(.75):.2f})")
print(f"胰岛素峰时间分布(分): {a['INS峰时间'].value_counts().sort_index().to_dict()}")
print(f"延迟峰值型(≥120min): {a['延迟峰值'].sum()} ({a['延迟峰值'].mean()*100:.1f}%)")

print("\n--- 并发症患病率(分析集) ---")
for c in ["DPN","斑块","脂肪肝","糖网","任一并发症"]:
    v = a[c]
    print(f"{c}: {int(v.sum())}/{v.notna().sum()} ({v.mean()*100:.1f}%)")

# --- 分组1：HOMA-IR 三分位 × DPN/斑块/脂肪肝 ---
a["IR组"] = pd.qcut(a["HOMA_IR"], 3, labels=["T1(低IR)","T2","T3(高IR)"])
a["B组"]  = pd.qcut(a["HOMA_B"], 3, labels=["T1(低β)","T2","T3(高β)"])

def crosstab(group):
    out = {}
    for g, idx in a.groupby(group, observed=True).groups.items():
        r = {}
        for c in ["DPN","斑块","脂肪肝","糖网"]:
            v = a.loc[idx, c]
            r[c] = f"{v.mean()*100:.0f}%({int(v.sum())}/{v.notna().sum()})"
        r["n"] = len(idx)
        out[g] = r
    return pd.DataFrame(out).T

print("\n--- HOMA-IR 三分位 × 并发症患病率 ---")
print(crosstab("IR组").to_string())
print("\n--- HOMA-β 三分位 × 并发症患病率 ---")
print(crosstab("B组").to_string())

# --- 分组2：IR×β 四象限 ---
ir_med, b_med = a["HOMA_IR"].median(), a["HOMA_B"].median()
def quad(r):
    if pd.isna(r["HOMA_IR"]) or pd.isna(r["HOMA_B"]): return np.nan
    hi_ir, hi_b = r["HOMA_IR"] >= ir_med, r["HOMA_B"] >= b_med
    return { (True,True):"高IR+β代偿", (True,False):"高IR+β失代偿",
             (False,True):"低IR+β保留", (False,False):"低IR+低β(双低)" }[(hi_ir,hi_b)]
a["象限"] = a.apply(quad, axis=1)
print(f"\n(中位数切点: HOMA-IR={ir_med:.2f}, HOMA-β={b_med:.1f})")
print("--- IR×β 四象限 × 并发症 ---")
print(crosstab("象限").to_string())

# --- 分组3：延迟峰值 × DPN ---
print("\n--- 胰岛素延迟峰值 × 并发症 ---")
print(crosstab("延迟峰值").to_string())

a.to_pickle(r"D:\投稿\总院数据库\总院数据库\_analysis_set.pkl")
print("\n[done]")
