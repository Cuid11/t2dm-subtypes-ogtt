# -*- coding: utf-8 -*-
"""External validation in NHANES: centroid projection + independent re-clustering
+ external test of the SIRD/MOD-like -> fatty liver association.

Inputs:  _clustered.pkl (primary cohort, n=339; not distributed -- patient data)
         nhanes_cohort.csv (from nhanes_cohort.py)
Outputs: nhanes_cohort_labeled.csv, nhanes_subtype_distribution.csv,
         nhanes_validation_results.txt
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import statsmodels.api as sm

VARS_OWN = ["age", "bmi", "hba1c", "lnhoma_ir", "lnhoma_b"]  # renamed primary-cohort columns
VARS_NH = ["age", "bmi", "hba1c", "lnhoma_ir", "lnhoma_b"]
ORDER = ["SIDD-like", "SIRD/MOD-like", "Hyperglycaemic", "MD-like"]

own = pd.read_pickle("_clustered.pkl")
nh = pd.read_csv("nhanes_cohort.csv")

# 1. Primary-cohort centroids in primary z-space
sc_own = StandardScaler().fit(own[VARS_OWN])
own_z = sc_own.transform(own[VARS_OWN])
cent = own.assign(**{v: own_z[:, i] for i, v in enumerate(VARS_OWN)}) \
          .groupby("subtype")[VARS_OWN].mean().reindex(ORDER)

def assign_by_centroid(z):
    d = np.linalg.norm(z[:, None, :] - cent.values[None, :, :], axis=2)
    return cent.index.values[d.argmin(axis=1)]

# 2. Projection (within-NHANES z-standardisation, as in replication studies)
sc_nh = StandardScaler().fit(nh[VARS_NH])
nh_z = sc_nh.transform(nh[VARS_NH])
nh["proj_subtype"] = assign_by_centroid(nh_z)

# 3. Independent de novo k-means (k=4) within NHANES, labels mapped by signature
km = KMeans(n_clusters=4, n_init=50, random_state=42).fit(nh_z)
nh["kmeans_raw"] = km.labels_
sig = nh.groupby("kmeans_raw")[VARS_NH].mean()
name_map, remain = {}, set(sig.index)
sidd = sig["lnhoma_b"].idxmin();  name_map[sidd] = "SIDD-like";      remain.discard(sidd)
sird = sig.loc[list(remain), "bmi"].idxmax(); name_map[sird] = "SIRD/MOD-like"; remain.discard(sird)
md = sig.loc[list(remain), "age"].idxmax();   name_map[md] = "MD-like";        remain.discard(md)
for r in remain:
    name_map[r] = "Hyperglycaemic"
nh["indep_subtype"] = nh["kmeans_raw"].map(name_map)

ari = adjusted_rand_score(nh["proj_subtype"], nh["indep_subtype"])

# 4. Distribution comparison
prop = lambda s: s.value_counts(normalize=True).reindex(ORDER)
cmp_tab = pd.DataFrame({
    "own_%": prop(own["subtype"]) * 100,
    "NHANES_proj_%": prop(nh["proj_subtype"]) * 100,
    "NHANES_indep_%": prop(nh["indep_subtype"]) * 100}).round(1)

# 5. Association: subtype vs FLI >=60 (reference: Hyperglycaemic)
nh["fli60"] = (nh["fli"] >= 60).astype(float)
ana = nh.dropna(subset=["fli60", "age", "sex"]).copy()

def run_logit(df, y, xvar, ref, covars):
    X = pd.get_dummies(df[xvar]).drop(columns=[ref]).astype(float)
    for c in covars:
        X[c] = pd.get_dummies(df[c]).iloc[:, 0].astype(float) if df[c].dtype == object else df[c].astype(float)
    X = sm.add_constant(X)
    m = sm.Logit(df[y], X).fit(disp=0)
    return pd.DataFrame({"OR": np.exp(m.params), "lo": np.exp(m.conf_int()[0]),
                         "hi": np.exp(m.conf_int()[1]), "p": m.pvalues}).round(3)

res = {}
for method in ["proj_subtype", "indep_subtype"]:
    for tag, cov in [("M1", []), ("M2", ["age", "sex"])]:
        res[f"{method}_{tag}"] = run_logit(ana, "fli60", method, "Hyperglycaemic", cov)

# 6. CAP sensitivity (2017-2018 elastography subsample, SIRD/MOD-like vs others)
nh["cap248"] = np.where(nh["LUXCAPM"].isna(), np.nan, (nh["LUXCAPM"] >= 248).astype(float))
cap = nh.dropna(subset=["cap248", "age"]).copy()
cap["sird"] = (cap["proj_subtype"] == "SIRD/MOD-like").astype(int)
m = sm.Logit(cap["cap248"], sm.add_constant(cap[["sird", "age"]].astype(float))).fit(disp=0)
ci = m.conf_int()
cap_or = (np.exp(m.params["sird"]), np.exp(ci.loc["sird", 0]), np.exp(ci.loc["sird", 1]), m.pvalues["sird"])

with open("nhanes_validation_results.txt", "w", encoding="utf-8") as f:
    f.write(f"ARI proj-vs-indep: {ari:.3f}\n\nDistribution:\n{cmp_tab}\n\n")
    for k, v in res.items():
        f.write(f"{k}:\n{v}\n\n")
    f.write(f"CAP sensitivity SIRD/MOD-like vs others (age-adjusted): OR {cap_or[0]:.2f} "
            f"({cap_or[1]:.2f}-{cap_or[2]:.2f}), p={cap_or[3]:.3f}\n")
nh.to_csv("nhanes_cohort_labeled.csv", index=False)
cmp_tab.to_csv("nhanes_subtype_distribution.csv")
print("ARI:", round(ari, 3))
print(cmp_tab)
for k, v in res.items():
    print(k); print(v)
print("CAP sensitivity OR:", cap_or)
