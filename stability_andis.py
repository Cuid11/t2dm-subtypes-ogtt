# -*- coding: utf-8 -*-
"""
分型证据链加固：
Part A. 聚类稳定性：非参数 bootstrap（B=1000），Jaccard 系数 + ARI（Hennig clusterboot 式）
Part B. ANDIS 质心互验：性别分层最近质心指派（Ahlqvist 2018 补充材料质心坐标），
        与自建 4 类做交叉表 + Cohen's kappa
注意：本队列 HOMA 为 HOMA1（胰岛素法），ANDIS 质心基于 HOMA2（C肽法），
     采用本队列内 z 标准化后计算欧氏距离（Prasad 2021 等同款做法的变体），局限写入讨论。
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(42)
cc = pd.read_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered.pkl")
print(f"聚类样本 n={len(cc)}, 亚型分布: {cc['亚型'].value_counts().to_dict()}")

feats_raw = ["年龄_c", "BMI_c", "HbA1c_c", "HOMA_IR", "HOMA_B"]

def prep(df):
    """复刻原聚类管线：HOMA 缩尾1%/99% -> log -> 5特征z标准化"""
    d = df.copy()
    for c in ["HOMA_IR", "HOMA_B"]:
        lo, hi = d[c].quantile(0.01), d[c].quantile(0.99)
        d[c] = d[c].clip(lo, hi)
        d["ln" + c] = np.log(d[c])
    X = StandardScaler().fit_transform(d[["年龄_c", "BMI_c", "HbA1c_c", "lnHOMA_IR", "lnHOMA_B"]])
    return X

def label_clusters(prof):
    """与原脚本一致的命名规则"""
    labels = {}
    rest = set(prof.index)
    sidd = prof["HOMA_B"].idxmin();  labels[sidd] = "SIDD样"; rest.discard(sidd)
    mod  = prof.loc[list(rest), "BMI_c"].idxmax();  labels[mod] = "SIRD/MOD样"; rest.discard(mod)
    md   = prof.loc[list(rest), "年龄_c"].idxmax(); labels[md] = "MD样"; rest.discard(md)
    labels[list(rest)[0]] = "高糖型"
    return labels

ORDER = ["SIDD样", "SIRD/MOD样", "高糖型", "MD样"]
lab_map = {"SIDD样(胰岛素缺乏)": "SIDD样", "SIRD/MOD样(肥胖高IR)": "SIRD/MOD样",
           "高糖型(β相对不足)": "高糖型", "MD样(年长温和)": "MD样"}
cc["orig4"] = cc["亚型"].map(lab_map)
orig_lab = cc["orig4"].values

# ================= Part A: bootstrap 稳定性 =================
B = 1000
n = len(cc)
jac_sum = {k: 0.0 for k in ORDER}
jac_cnt = {k: 0 for k in ORDER}
ari_list = []

for b in range(B):
    idx = rng.integers(0, n, n)          # 有放回抽样（允许重复）
    boot = cc.iloc[idx]
    Xb = prep(boot)
    km = KMeans(n_clusters=4, n_init=10, random_state=b).fit(Xb)
    boot = boot.copy()
    boot["cl"] = km.labels_
    # 用同一命名规则给 bootstrap 簇命名，保证语义对齐
    prof = boot.groupby("cl")[feats_raw].mean()
    try:
        names = label_clusters(prof)
    except Exception:
        continue
    boot["b4"] = boot["cl"].map(names)
    # 出现在该 resample 中的唯一个体
    present = boot.drop_duplicates(subset=cc.index.name or None)
    present = boot.loc[~boot.index.duplicated(keep="first")]
    # Jaccard：每个原始簇 vs 同名 bootstrap 簇（基于唯一个体）
    for k in ORDER:
        A = set(cc.index[cc["orig4"] == k]) & set(present.index)
        Bset = set(present.index[present["b4"] == k])
        if len(A) == 0 or len(Bset) == 0:
            continue
        j = len(A & Bset) / len(A | Bset)
        jac_sum[k] += j; jac_cnt[k] += 1
    # ARI（唯一个体上）
    ari_list.append(adjusted_rand_score(present["orig4"], present["b4"]))
    if (b + 1) % 200 == 0:
        print(f"  bootstrap {b+1}/{B} ...")

jac_mean = {k: jac_sum[k] / jac_cnt[k] for k in ORDER}
print("\n=== Part A: bootstrap 聚类稳定性 (B=1000) ===")
for k in ORDER:
    tag = "稳定(≥0.75)" if jac_mean[k] >= 0.75 else ("中等(0.6-0.75)" if jac_mean[k] >= 0.6 else "偏弱(<0.6)")
    print(f"  {k:12s}: mean Jaccard = {jac_mean[k]:.3f}  [{tag}]")
print(f"  整体: mean ARI = {np.mean(ari_list):.3f} (SD {np.std(ari_list):.3f}), "
      f"ARI≥0.75 占比 {np.mean([a>=0.75 for a in ari_list])*100:.1f}%")

# ================= Part B: ANDIS 最近质心互验 =================
# Ahlqvist 2018 (Lancet D&E) 补充材料：性别分层 z 标准化质心坐标
# 列顺序: HbA1c, BMI, Age at onset, HOMA2-B, HOMA2-IR
CENT = {
    "女": {
        "SIDD": [ 1.8702613, -0.2415449, -0.1929637, -0.97446899,  0.0564690],
        "SIRD": [-0.2548480,  0.5189057,  0.3214557,  1.35581907,  1.1801933],
        "MOD":  [-0.3003478,  0.6683606, -0.9388278, -0.03556857, -0.1405151],
        "MARD": [-0.4582762, -0.5854255,  0.5980588, -0.14552652, -0.4254893],
    },
    "男": {
        "SIDD": [ 1.52185804, -0.4284673, -0.4017103, -0.98397328, -0.1630751],
        "SIRD": [-0.39080167,  0.5396294,  0.4235841,  1.29059153,  1.1801031],
        "MOD":  [-0.66915764,  1.0305317, -1.0157681,  0.15742222,  0.1343923],
        "MARD": [-0.5367578,  -0.4776681,  0.5031031, -0.09004338, -0.4233873],
    },
}

d2 = cc.copy()
d2["sex_str"] = np.where(d2["男"] == 1, "男", "女")
andis_lab = np.empty(len(d2), dtype=object)
dist_mat = np.zeros((len(d2), 4))
ANDIS_ORDER = ["SIDD", "SIRD", "MOD", "MARD"]

for sex in ["男", "女"]:
    m = (d2["sex_str"] == sex).values
    sub = d2[m]
    # 本队列性别内 z 标准化（HOMA 用原尺度，与 Ahlqvist 质心空间对齐的常用近似）
    Z = StandardScaler().fit_transform(sub[["HbA1c_c", "BMI_c", "年龄_c", "HOMA_B", "HOMA_IR"]])
    C = np.array([CENT[sex][k] for k in ANDIS_ORDER])
    # 欧氏距离
    dist = np.sqrt(((Z[:, None, :] - C[None, :, :]) ** 2).sum(axis=2))
    andis_lab[m] = np.array(ANDIS_ORDER)[dist.argmin(axis=1)]
    dist_mat[m] = dist

d2["ANDIS"] = andis_lab
# 与最近质心的相对距离（次近-最近），越小越"边界"
sd = np.sort(dist_mat, axis=1)
d2["margin"] = sd[:, 1] - sd[:, 0]

print("\n=== Part B: ANDIS 最近质心指派结果 ===")
print("ANDIS 亚型分布:", pd.Series(andis_lab).value_counts().to_dict())
ct = pd.crosstab(d2["orig4"], d2["ANDIS"]).reindex(index=ORDER, columns=ANDIS_ORDER).fillna(0).astype(int)
print("\n交叉表（行=自建聚类, 列=ANDIS指派）:")
print(ct.to_string())

# 最优一一映射（Hungarian）→ 一致率 + kappa
cost = -ct.values
r, cix = linear_sum_assignment(cost)
mapping = {ORDER[i]: ANDIS_ORDER[j] for i, j in zip(r, cix)}
print("\n最优映射:", mapping)
mapped = d2["orig4"].map(mapping)
agree = (mapped == d2["ANDIS"]).mean()
kap = cohen_kappa_score(mapped, d2["ANDIS"])
print(f"一致率 = {agree*100:.1f}%, Cohen's kappa = {kap:.3f}")

# 粗化为3类（ANDIS 的 SIRD+MOD 合并对应我们的 SIRD/MOD样）
m3_andis = d2["ANDIS"].replace({"SIRD": "SIRD/MOD", "MOD": "SIRD/MOD"})
m3_ours = d2["orig4"].replace({"SIRD/MOD样": "SIRD/MOD", "SIDD样": "SIDD", "MD样": "MARD"})
ct3 = pd.crosstab(m3_ours, m3_andis)
print("\n粗化交叉表（高糖型无ANDIS对应类，仅展示）:")
print(ct3.to_string())
core = (m3_ours != "高糖型")
agree3 = (m3_ours[core] == m3_andis[core]).mean()
kap3 = cohen_kappa_score(m3_ours[core], m3_andis[core])
print(f"剔除高糖型后(有ANDIS对应者 n={core.sum()}): 一致率 = {agree3*100:.1f}%, kappa = {kap3:.3f}")

print(f"\n边界个体(margin<0.5): {(d2['margin']<0.5).sum()} ({(d2['margin']<0.5).mean()*100:.1f}%)")

# ================= 导出 =================
d2.to_pickle(r"D:\投稿\总院数据库\总院数据库\_clustered_andis.pkl")
with pd.ExcelWriter(r"D:\投稿\总院数据库\总院数据库\分型验证结果.xlsx") as w:
    pd.DataFrame({
        "亚型": ORDER,
        "mean_Jaccard": [round(jac_mean[k], 3) for k in ORDER],
        "判定": ["稳定(≥0.75)" if jac_mean[k] >= 0.75 else ("中等(0.6–0.75)" if jac_mean[k] >= 0.6 else "偏弱(<0.6)") for k in ORDER],
    }).to_excel(w, sheet_name="S6_bootstrap稳定性", index=False)
    ct.to_excel(w, sheet_name="S7_ANDIS互验交叉表")
    pd.DataFrame({"指标": ["ANDIS一致率(最优映射)", "Cohen's kappa", "剔除高糖型后一致率", "剔除后kappa",
                          "mean_ARI", "ARI_SD", "ARI≥0.75占比"],
                  "数值": [f"{agree*100:.1f}%", round(kap, 3), f"{agree3*100:.1f}%", round(kap3, 3),
                          round(np.mean(ari_list), 3), round(np.std(ari_list), 3),
                          f"{np.mean([a>=0.75 for a in ari_list])*100:.1f}%"]}
                ).to_excel(w, sheet_name="S7_汇总", index=False)
print("\n[saved] 分型验证结果.xlsx, _clustered_andis.pkl")
