# -*- coding: utf-8 -*-
"""Build the NHANES 2007-2018 validation cohort: laboratory-defined, previously
undiagnosed and untreated diabetes (n=703).

Inclusion: age >=18, fasting morning subsample, non-pregnant,
FPG >=7.0 mmol/L or HbA1c >=6.5%, no self-reported physician diagnosis
(excluding borderline), no insulin or oral glucose-lowering medication,
complete clustering variables (age, BMI, HbA1c, FPG, fasting insulin), FPG>3.5.
Outputs: nhanes_cohort.csv
"""
import pandas as pd
import numpy as np

D = "nhanes_data"
CYCLES = ["E", "F", "G", "H", "I", "J"]
frames = []
for sfx in CYCLES:
    demo = pd.read_sas(f"{D}/DEMO_{sfx}.XPT", format="xport")
    keep_demo = [c for c in ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "RIDEXPRG", "WTMEC2YR"] if c in demo.columns]
    demo = demo[keep_demo]
    bmx = pd.read_sas(f"{D}/BMX_{sfx}.XPT", format="xport")[["SEQN", "BMXBMI", "BMXWAIST"]]
    ghb = pd.read_sas(f"{D}/GHB_{sfx}.XPT", format="xport")[["SEQN", "LBXGH"]]
    glu = pd.read_sas(f"{D}/GLU_{sfx}.XPT", format="xport")
    gkeep = [c for c in ["SEQN", "WTSAF2YR", "LBXGLU", "LBXIN", "PHAFSTHR"] if c in glu.columns]
    glu = glu[gkeep]
    if "LBXIN" not in glu.columns:  # cycles H/I/J: insulin lives in INS_<cycle>
        ins = pd.read_sas(f"{D}/INS_{sfx}.XPT", format="xport")
        ikeep = [c for c in ["SEQN", "WTSAF2YR", "LBXIN", "PHAFSTHR"] if c in ins.columns]
        glu = glu.merge(
            ins[ikeep].drop(columns=[c for c in ["WTSAF2YR", "PHAFSTHR"] if c in ikeep and c in glu.columns], errors="ignore"),
            on="SEQN", how="left", suffixes=("", "_ins"))
        if "WTSAF2YR" not in glu.columns and "WTSAF2YR_ins" in glu.columns:
            glu["WTSAF2YR"] = glu["WTSAF2YR_ins"]
    trig = pd.read_sas(f"{D}/TRIGLY_{sfx}.XPT", format="xport")[["SEQN", "LBXTR"]]
    bio = pd.read_sas(f"{D}/BIOPRO_{sfx}.XPT", format="xport")[["SEQN", "LBXSGTSI"]]
    diq = pd.read_sas(f"{D}/DIQ_{sfx}.XPT", format="xport")
    dkeep = [c for c in ["SEQN", "DIQ010", "DIQ050", "DIQ070"] if c in diq.columns]
    diq = diq[dkeep]
    df = (demo.merge(bmx, on="SEQN").merge(ghb, on="SEQN").merge(glu, on="SEQN")
          .merge(trig, on="SEQN", how="left").merge(bio, on="SEQN", how="left")
          .merge(diq, on="SEQN", how="left"))
    df["cycle"] = sfx
    frames.append(df)

raw = pd.concat(frames, ignore_index=True)
raw["sex"] = raw["RIAGENDR"].map({1: "Male", 2: "Female"})
raw["age"] = raw["RIDAGEYR"]
raw["fpg_mgdl"] = raw["LBXGLU"]
raw["fpg"] = raw["LBXGLU"] / 18.0          # mmol/L
raw["ins"] = raw["LBXIN"]                  # uU/mL
raw["hba1c"] = raw["LBXGH"]
raw["bmi"] = raw["BMXBMI"]
raw["waist"] = raw["BMXWAIST"]
raw["tg"] = raw["LBXTR"]                  # mg/dL
raw["ggt"] = raw["LBXSGTSI"]              # U/L

df = raw[raw["age"] >= 18]
df = df[df["WTSAF2YR"] > 0]                # fasting morning subsample
if "RIDEXPRG" in df.columns:
    df = df[df["RIDEXPRG"] != 1]            # exclude pregnancy

dm_lab = (df["fpg"] >= 7.0) | (df["hba1c"] >= 6.5)
no_dx = ~df["DIQ010"].isin([1, 3, 7, 9])     # exclude self-reported dx / borderline / refused
no_med = (df["DIQ050"] != 1) & (df["DIQ070"] != 1)
df = df[dm_lab & no_dx & no_med].copy()

df = df.dropna(subset=["age", "bmi", "hba1c", "fpg", "ins", "waist"])
df = df[df["fpg"] > 3.5]

df["homa_ir"] = df["fpg"] * df["ins"] / 22.5
df["homa_b"] = 20 * df["ins"] / (df["fpg"] - 3.5)
df = df[np.isfinite(df["homa_ir"]) & np.isfinite(df["homa_b"]) & (df["homa_b"] > 0) & (df["homa_ir"] > 0)]

for v, newv in [("homa_ir", "lnhoma_ir"), ("homa_b", "lnhoma_b")]:
    df[newv] = np.log(df[v])
    lo, hi = df[newv].quantile([0.01, 0.99])
    df[newv] = df[newv].clip(lo, hi)

# Fatty liver index (Bedogni 2006)
xb = (0.953 * np.log(df["tg"]) + 0.139 * df["bmi"]
      + 0.718 * np.log(df["ggt"]) + 0.053 * df["waist"] - 15.745)
df["fli"] = np.exp(xb) / (1 + np.exp(xb)) * 100

# CAP elastography (2017-2018 only)
lux = pd.read_sas(f"{D}/LUX_J.XPT", format="xport")[["SEQN", "LUXCAPM", "LUXSMED"]]
df = df.merge(lux, on="SEQN", how="left")

df["wgt"] = df["WTSAF2YR"] / 6.0  # pooled 12-year fasting weight (prevalence estimates only)
df.to_csv("nhanes_cohort.csv", index=False)
print("saved nhanes_cohort.csv, n =", len(df))
