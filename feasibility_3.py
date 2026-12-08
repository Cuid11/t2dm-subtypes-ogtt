# -*- coding: utf-8 -*-
"""数据清洗核查 + DPN编码验证 + 峰值180min曲线核查"""
import pandas as pd
import numpy as np

df = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_full_dm.pkl")
a  = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_analysis_set.pkl")

c_bmi = [c for c in df.columns if c.startswith("【BMI】")][0]
c_hb  = [c for c in df.columns if c.startswith("【HbA1c】")][0]
c_h   = [c for c in df.columns if c.startswith("【身高】")][0]
c_w   = [c for c in df.columns if c.startswith("【体重】")][0]

bmi = pd.to_numeric(a[c_bmi], errors="coerce")
hb  = pd.to_numeric(a[c_h], errors="coerce"), 
print("--- BMI 异常值 ---")
print(f"BMI>50 或 <14 的例数: {((bmi>50)|(bmi<14)).sum()}")
print("异常BMI原始值:", sorted(bmi[(bmi>50)|(bmi<14)].dropna().unique())[:20])

hba1c = pd.to_numeric(a[c_hb], errors="coerce")
print(f"\nHbA1c>20 或 <4: {((hba1c>20)|(hba1c<4)).sum()}")
print("异常HbA1c:", sorted(hba1c[(hba1c>20)|(hba1c<4)].dropna().unique())[:20])

# 用身高体重反算BMI看看能否纠正
h = pd.to_numeric(a[c_h], errors="coerce")/100
w = pd.to_numeric(a[c_w], errors="coerce")
bmi_calc = w/h**2
bad = ((bmi>50)|(bmi<14)) & bmi_calc.between(14,50)
print(f"\nBMI异常但可用身高体重纠正: {bad.sum()}")
print(f"纠正后BMI: {bmi.where(~((bmi>50)|(bmi<14)), bmi_calc).describe().round(1).to_dict()}")

# --- DPN 编码验证 ---
c_sens  = [c for c in df.columns if c.startswith("【感觉神经】")][0]
c_motor = [c for c in df.columns if c.startswith("【运动神经】")][0]
c_emg   = [c for c in df.columns if c.startswith("【肌电图】")][0]
sens = pd.to_numeric(a[c_sens], errors="coerce")
motor= pd.to_numeric(a[c_motor], errors="coerce")
emg  = pd.to_numeric(a[c_emg], errors="coerce")
print("\n--- DPN 构成 ---")
print(f"感觉神经=1: {(sens==1).sum()}/{sens.notna().sum()}")
print(f"运动神经=1: {(motor==1).sum()}/{motor.notna().sum()}")
print(f"减慢条数>0: {(emg>0).sum()}/{emg.notna().sum()}")
print(f"减慢条数分布: {emg.value_counts().sort_index().to_dict()}")

# --- 峰值在180min的曲线形态 ---
glu = [c for c in df.columns if c.startswith("【OGTT】")]
ins = [c for c in df.columns if c.startswith("【胰岛素】") and "INS" in c]
I = a[ins].apply(pd.to_numeric, errors="coerce")
peak180 = a["INS峰时间"] == 180
still_rising = (I[ins[4]] > I[ins[3]])  # 180 > 120
print(f"\n峰值180min: {peak180.sum()}, 其中180>120(持续上升型): {(peak180 & still_rising).sum()}")
print(f"峰值120min: {(a['INS峰时间']==120).sum()}")

# 胰岛素180分钟值是否仍高于空腹(曲线未回落)
high180 = I[ins[4]] > I[ins[0]]
print(f"180min胰岛素仍高于空腹: {high180.sum()} ({high180.mean()*100:.0f}%)")
