# -*- coding: utf-8 -*-
"""主攻①数据可行性分析：初发T2DM × OGTT五点 × 并发症检查 完整度"""
import pandas as pd
import numpy as np

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

path = r"D:\投稿\总院数据库\总院数据库\【糖尿病+体脂分析】内分泌糖尿病数据库（更新至2026.10.20）.xlsx"
df = pd.read_excel(path, sheet_name="Sheet1")
df.columns = [str(c).replace("\n", " ").strip() for c in df.columns]

def col(name):
    """按前缀找列"""
    hits = [c for c in df.columns if c.startswith(name)]
    assert len(hits) == 1, f"{name}: {hits}"
    return hits[0]

def num(c):
    return pd.to_numeric(df[c], errors="coerce")

print(f"总样本量: {len(df)}")

# ---- 基本标识 ----
c_dm   = col("【糖尿病】")
c_fa   = col("【初发DM】") if any(c.startswith("【初发DM】") for c in df.columns) else col("【初发DM】".replace("【"," 【"))
c_fa   = [c for c in df.columns if "初发DM" in c][0]
c_bc   = [c for c in df.columns if "DM病程" in c][0]
c_age  = col("【年龄】")
c_sex  = [c for c in df.columns if c.startswith("【性别】")][0]
c_bmi  = col("【BMI】")
c_hba1c= col("【HbA1c】")

dm_flag = num(c_dm)
fa_flag = num(c_fa)
print(f"糖尿病=1: {(dm_flag==1).sum()}")
print(f"初发DM=1: {(fa_flag==1).sum()}")
print(f"初发DM缺失: {fa_flag.isna().sum()}")

# 初发与病程交叉验证
duration = num(c_bc)
print(f"\nDM病程分布(月): median={duration.median()}, min={duration.min()}, max={duration.max()}")
print(f"病程<=1月的例数: {(duration<=1).sum()}   病程=0: {(duration==0).sum()}")

sub = df[fa_flag == 1].copy()
print(f"\n========= 初发DM亚组 n={len(sub)} =========")

def snum(c, frame):
    return pd.to_numeric(frame[c], errors="coerce")

# ---- OGTT 五点完整度 ----
glu = [c for c in df.columns if c.startswith("【OGTT】")]
ins = [c for c in df.columns if c.startswith("【胰岛素】") and "INS" in c]
cp  = [c for c in df.columns if c.startswith("【C肽】")]
print(f"血糖时间点列: {len(glu)}, 胰岛素列: {len(ins)}, C肽列: {len(cp)}")

def completeness(frame, cols):
    return frame[cols].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)

g5  = completeness(sub, glu)
i5  = completeness(sub, ins)
c5  = completeness(sub, cp)
ogtt_full = g5 & i5 & c5
print(f"\n--- OGTT 完整度 (初发DM n={len(sub)}) ---")
print(f"五点血糖全: {g5.sum()} ({g5.mean()*100:.1f}%)")
print(f"五点胰岛素全: {i5.sum()} ({i5.mean()*100:.1f}%)")
print(f"五点C肽全: {c5.sum()} ({c5.mean()*100:.1f}%)")
print(f"OGTT五点全套(糖+INS+C肽): {ogtt_full.sum()} ({ogtt_full.mean()*100:.1f}%)")

# ---- 并发症检查完整度 ----
c_emg_n  = [c for c in df.columns if c.startswith("【肌电图】")][0]
c_sens   = [c for c in df.columns if c.startswith("【感觉神经】")][0]
c_motor  = [c for c in df.columns if c.startswith("【运动神经】")][0]
c_plaq   = [c for c in df.columns if c.startswith("【斑块数】")][0]
c_carot  = [c for c in df.columns if c.startswith("【主要结论】")][0]
c_fat    = [c for c in df.columns if c.startswith("【脂肪肝】")][0]
c_dr     = [c for c in df.columns if c.startswith("【糖网分级】")][0]
c_vitd   = col("【25-维生素D】")

emg_ok  = snum(c_emg_n, sub).notna() | snum(c_sens, sub).notna() | snum(c_motor, sub).notna()
plaq_ok = snum(c_plaq, sub).notna()
fat_ok  = snum(c_fat, sub).notna()
dr_ok   = snum(c_dr, sub).notna()
vitd_ok = snum(c_vitd, sub).notna()
hba1c_ok= snum(c_hba1c, sub).notna()

print(f"\n--- 并发症检查完整度 (初发DM n={len(sub)}) ---")
for name, s in [("肌电图/神经传导", emg_ok), ("颈动脉斑块数", plaq_ok),
                ("脂肪肝", fat_ok), ("糖网分级", dr_ok),
                ("25-维生素D", vitd_ok), ("HbA1c", hba1c_ok)]:
    print(f"{name}: {s.sum()} ({s.mean()*100:.1f}%)")

# ---- 关键交集 ----
print(f"\n--- 关键交集 (初发DM内) ---")
combos = [
    ("OGTT全套 ∩ 肌电图", ogtt_full & emg_ok),
    ("OGTT全套 ∩ 斑块", ogtt_full & plaq_ok),
    ("OGTT全套 ∩ 脂肪肝", ogtt_full & fat_ok),
    ("OGTT全套 ∩ 肌电图 ∩ 斑块 ∩ 脂肪肝", ogtt_full & emg_ok & plaq_ok & fat_ok),
    ("OGTT全套 ∩ 肌电图 ∩ 斑块 ∩ 脂肪肝 ∩ 糖网", ogtt_full & emg_ok & plaq_ok & fat_ok & dr_ok),
]
for name, m in combos:
    print(f"{name}: {m.sum()}")

# 保存中间结果供下一步
sub.to_pickle(r"D:\投稿\总院数据库\总院数据库\_sub_fa_dm.pkl")
df.to_pickle(r"D:\投稿\总院数据库\总院数据库\_full_dm.pkl")
print("\n[done] 中间结果已缓存")
