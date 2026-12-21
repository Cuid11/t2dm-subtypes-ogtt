# -*- coding: utf-8 -*-
"""拔高升级包：时间外验证 / E-value / NNS筛查转化 / 联合条件模型 / 亚组交互"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, brier_score_loss

df = pd.read_pickle('_clustered.pkl')
df['HDL'] = pd.to_numeric(df['【HDL-C】'], errors='coerce')
df['FPG'] = pd.to_numeric(df['【OGTT】 0分血糖'], errors='coerce')
df['腰围'] = pd.to_numeric(df['【腰围】 cm'], errors='coerce')
df['TG'] = pd.to_numeric(df['【TG】 甘油三酯'], errors='coerce')
df['GGT'] = pd.to_numeric(df['【GGT】 γ谷氨酰胺'], errors='coerce')
df['吸烟'] = (pd.to_numeric(df['【吸烟史】 0=否 1=是'], errors='coerce') > 0).astype(float).where(df['【吸烟史】 0=否 1=是'].notna())
df['高血压'] = (pd.to_numeric(df['【高血压史】 0=否 1=是'], errors='coerce') > 0).astype(float).where(df['【高血压史】 0=否 1=是'].notna())
df['LDL'] = pd.to_numeric(df['【LDL-C】'], errors='coerce')
eta = 0.953*np.log(df['TG'] * 88.57) + 0.139*df['BMI_c'] + 0.718*np.log(df['GGT']) + 0.053*df['腰围'] - 15.745
df['FLI'] = np.exp(eta)/(1+np.exp(eta))*100
df['入院'] = pd.to_datetime(df['【入院时间】'], errors='coerce')
df['SIRD'] = (df['亚型'] == 'SIRD/MOD样(肥胖高IR)').astype(int)

rng = np.random.default_rng(42)

def auc_ci(y, p, n_boot=1000):
    a = roc_auc_score(y, p)
    n = len(y)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], p[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def calib_slope(y, p):
    eps = 1e-6
    pc = np.clip(p, eps, 1 - eps)
    lp = np.log(pc / (1 - pc))
    return smf.logit('y ~ lp', data=pd.DataFrame({'y': y, 'lp': lp})).fit(disp=0).params['lp']

# ============ 1. 时间外验证 ============
print('=' * 20, '1. 时间外验证 (train ≤2025, test 2026)')
SPEC = {
    '颈动脉斑块': ('斑块', ['年龄_c', 'BMI_c', 'HDL']),
    '脂肪肝': ('脂肪肝', ['年龄_c', '男', 'BMI_c', '腰围', 'HbA1c_c', 'FPG', 'lnHOMA_IR', 'HDL', '吸烟', '高血压']),
    'DPN(≥2条神经)': ('DPN_2条以上', ['年龄_c', 'lnHOMA_IR', 'HDL']),
}
tv_rows = []
for name, (y, xs) in SPEC.items():
    d = df[[y] + xs + ['入院']].dropna()
    tr = d[d['入院'] <= '2025-12-31']
    te = d[d['入院'] >= '2026-01-01']
    f = f"Q('{y}') ~ " + ' + '.join(xs)
    fit = smf.logit(f, data=tr).fit(disp=0)
    p_te = fit.predict(te)
    a, lo, hi = auc_ci(te[y].values, p_te.values)
    cs = calib_slope(te[y].values, p_te.values)
    br = brier_score_loss(te[y], p_te)
    p_tr = fit.predict(tr)
    a_tr, _, _ = auc_ci(tr[y].values, p_tr.values)
    tv_rows.append([name, len(tr), int(tr[y].sum()), len(te), int(te[y].sum()),
                    f'{a_tr:.3f}', f'{a:.3f} ({lo:.3f}-{hi:.3f})', f'{cs:.2f}', f'{br:.3f}'])
    print(f'{name}: train n={len(tr)}({int(tr[y].sum())}), test n={len(te)}({int(te[y].sum())}), '
          f'AUC_train={a_tr:.3f}, AUC_test={a:.3f} ({lo:.3f}-{hi:.3f}), calib={cs:.2f}, Brier={br:.3f}')
tv = pd.DataFrame(tv_rows, columns=['结局', '训练集n', '训练集事件', '测试集n(2026)', '测试集事件',
                                    '训练集AUC', '测试集AUC (95% CI)', '校准斜率', 'Brier'])

# ============ 2. E-value ============
print('=' * 20, '2. E-value')
def evalue(rr):
    return rr + np.sqrt(rr * (rr - 1)) if rr > 1 else np.nan
ev_rows = []
for label, orr, lo_ in [('主结果 SIRD/MOD→脂肪肝 (M3)', 2.883, 1.067),
                        ('标记口径敏感性分析', 4.56, 2.02),
                        ('排其他抗体阳性', 3.42, 1.22)]:
    ev_rows.append([label, f'OR {orr}', f'{evalue(orr):.2f}', f'{evalue(lo_):.2f}'])
    print(f'{label}: E-value={evalue(orr):.2f}, CI下限={evalue(lo_):.2f}')
ev = pd.DataFrame(ev_rows, columns=['分析', 'OR', 'E-value(点估计)', 'E-value(CI下限)'])

# ============ 3. NNS 筛查转化 ============
print('=' * 20, '3. 筛查转化率')
scr_rows = []
for y, yname in [('脂肪肝', '脂肪肝'), ('斑块', '颈动脉斑块'), ('DPN', 'DPN(≥1条)')]:
    for g, gen in [('SIRD/MOD样(肥胖高IR)', 'SIRD/MOD-like'), ('MD样(年长温和)', 'MD-like'),
                   ('SIDD样(胰岛素缺乏)', 'SIDD-like'), ('高糖型(β相对不足)', 'Hyperglycaemic')]:
        sub = df[df['亚型'] == g][y].dropna()
        allx = df[y].dropna()
        prev_s, prev_a = sub.mean(), allx.mean()
        capture = sub.sum() / allx.sum() * 100
        frac = len(sub) / len(allx) * 100
        scr_rows.append([yname, gen, len(sub), f'{prev_s*100:.1f}%', f'{prev_a*100:.1f}%',
                         f'{capture:.1f}%', f'{frac:.1f}%', f'{prev_s/prev_a:.2f}',
                         f'{1/prev_s:.2f} vs {1/prev_a:.2f}'])
scr = pd.DataFrame(scr_rows, columns=['结局', '亚型', 'N', '亚型患病率', '总患病率', '病例捕获率',
                                      '受检比例', '富集倍数', 'NNS vs 全人群'])
print(scr.to_string(index=False))
d = df[['脂肪肝', 'FLI']].dropna()
from sklearn.metrics import roc_curve
fpr, tpr, thr = roc_curve(d['脂肪肝'], d['FLI'])
cut = thr[np.argmax(tpr - fpr)]
rule = d['FLI'] >= cut
sens = (rule & (d['脂肪肝'] == 1)).sum() / (d['脂肪肝'] == 1).sum()
spec = (~rule & (d['脂肪肝'] == 0)).sum() / (d['脂肪肝'] == 0).sum()
ppv = (rule & (d['脂肪肝'] == 1)).sum() / rule.sum()
print(f'FLI Youden阈值={cut:.1f}: sens={sens:.3f}, spec={spec:.3f}, PPV={ppv:.3f}, tested={rule.mean()*100:.1f}%, NNS={1/ppv:.2f} vs {1/d["脂肪肝"].mean():.2f}')
fli_row = pd.DataFrame([['脂肪肝', f'FLI≥{cut:.0f} 规则(Youden)', int(rule.sum()), f'{ppv*100:.1f}%',
                         f'{d["脂肪肝"].mean()*100:.1f}%', f'敏感度{sens*100:.1f}%/特异度{spec*100:.1f}%',
                         f'{rule.mean()*100:.1f}%', f'{ppv/d["脂肪肝"].mean():.2f}',
                         f'{1/ppv:.2f} vs {1/d["脂肪肝"].mean():.2f}']], columns=scr.columns)
scr = pd.concat([scr, fli_row], ignore_index=True)

# ============ 4. 联合条件模型 ============
print('=' * 20, '4. 联合条件模型')
d = df[['脂肪肝', 'FLI', 'lnHOMA_IR', '年龄_c', '男']].dropna()
d['FLI_z'] = (d['FLI'] - d['FLI'].mean()) / d['FLI'].std()
d['IR_z'] = (d['lnHOMA_IR'] - d['lnHOMA_IR'].mean()) / d['lnHOMA_IR'].std()
fit = smf.logit('脂肪肝 ~ FLI_z + IR_z + 年龄_c + 男', data=d).fit(disp=0)
j_rows = []
for v in ['FLI_z', 'IR_z']:
    ci = fit.conf_int().loc[v]
    j_rows.append([v, f'{np.exp(fit.params[v]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f})',
                   f'{fit.pvalues[v]:.4f}'])
    print(f'{v}: OR per SD={np.exp(fit.params[v]):.2f} ({np.exp(ci[0]):.2f}-{np.exp(ci[1]):.2f}) p={fit.pvalues[v]:.4f}, n={len(d)}')
d2 = df[['脂肪肝', 'SIRD', 'lnHOMA_IR', '年龄_c', '男', '吸烟', '高血压', 'LDL']].dropna()
fit2 = smf.logit('脂肪肝 ~ SIRD + lnHOMA_IR + 年龄_c + 男 + 吸烟 + 高血压 + LDL', data=d2).fit(disp=0)
ci = fit2.conf_int().loc['SIRD']
j_rows.append(['SIRD亚型(条件于lnHOMA-IR+M3)',
               f'{np.exp(fit2.params["SIRD"]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f})',
               f'{fit2.pvalues["SIRD"]:.4f}'])
print(f'SIRD|lnHOMA-IR: OR={np.exp(fit2.params["SIRD"]):.2f} ({np.exp(ci[0]):.2f}-{np.exp(ci[1]):.2f}) p={fit2.pvalues["SIRD"]:.4f}, n={len(d2)}')
jm = pd.DataFrame(j_rows, columns=['项', 'OR (95% CI)', 'P'])

# ============ 5. 亚组交互 ============
print('=' * 20, '5. 亚组交互 (SIRD vs 高糖型 → 脂肪肝, M3)')
d3 = df[df['亚型'].isin(['SIRD/MOD样(肥胖高IR)', '高糖型(β相对不足)'])].copy()
d3 = d3[['脂肪肝', 'SIRD', '年龄_c', '男', '吸烟', '高血压', 'LDL']].dropna()
d3['男'] = d3['男'].astype(float)
d3['吸烟'] = d3['吸烟'].astype(float)
sg_rows = []
base_cov = {'男': '吸烟', '吸烟': '男'}
ALLCOV = ['年龄_c', '男', '吸烟', '高血压', 'LDL']
def fit_stratum(sub, drop_var=None):
    covs = [c for c in ALLCOV if c != drop_var and sub[c].nunique() > 1]
    f = smf.logit('脂肪肝 ~ SIRD + ' + ' + '.join(covs), data=sub).fit(disp=0)
    return f
for var, label, l0, l1 in [('男', '性别', '女', '男'), ('吸烟', '吸烟', '否', '是')]:
    for v, lab in [(0.0, l0), (1.0, l1)]:
        sub = d3[d3[var] == v]
        f = fit_stratum(sub, drop_var=var)
        ci = f.conf_int().loc['SIRD']
        sg_rows.append([label, lab, len(sub),
                        f'{np.exp(f.params["SIRD"]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f})', ''])
    fml = f'脂肪肝 ~ SIRD + {var} + SIRD:{var} + 年龄_c + LDL + 高血压 + {base_cov[var]}'
    inter = smf.logit(fml, data=d3).fit(disp=0)
    sg_rows[-1][4] = f"交互P={inter.pvalues[f'SIRD:{var}']:.3f}"
    print(label, '交互P=', f"{inter.pvalues[f'SIRD:{var}']:.3f}")
d3['年龄组'] = (d3['年龄_c'] >= 45).astype(float)
for v, lab in [(0.0, '<45'), (1.0, '≥45')]:
    sub = d3[d3['年龄组'] == v]
    ct = pd.crosstab(sub['SIRD'], sub['脂肪肝'])
    if (ct == 0).any().any():
        sird_prev = sub.loc[sub['SIRD'] == 1, '脂肪肝'].mean()
        sg_rows.append(['年龄', lab, len(sub),
                        f'不可估计（SIRD 亚型脂肪肝 {int(ct.loc[1,1])}/{int(ct.loc[1].sum())} = {sird_prev*100:.0f}%，完全分离）',
                        '不可估计（分离）'])
        continue
    f = smf.logit('脂肪肝 ~ SIRD + 年龄_c + 男 + 吸烟 + 高血压 + LDL', data=sub).fit(disp=0)
    ci = f.conf_int().loc['SIRD']
    sg_rows.append(['年龄', lab, len(sub),
                    f'{np.exp(f.params["SIRD"]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f})', ''])
if not any('不可估计' in str(r[3]) for r in sg_rows[-2:]):
    inter = smf.logit('脂肪肝 ~ SIRD*年龄组 + 年龄_c + 男 + 吸烟 + 高血压 + LDL', data=d3).fit(disp=0)
    sg_rows[-1][4] = f'交互P={inter.pvalues["SIRD:年龄组"]:.3f}'
    print('年龄 交互P=', f"{inter.pvalues['SIRD:年龄组']:.3f}")
else:
    print('年龄 ≥45 层完全分离，OR 与交互 P 不可估计')
sg = pd.DataFrame(sg_rows, columns=['亚组', '分层', 'n', 'SIRD vs 高糖型 OR (95% CI)', '交互P'])
print(sg.to_string(index=False))

with pd.ExcelWriter('升级分析结果.xlsx') as w:
    tv.to_excel(w, sheet_name='时间外验证', index=False)
    ev.to_excel(w, sheet_name='E-value', index=False)
    scr.to_excel(w, sheet_name='筛查转化', index=False)
    jm.to_excel(w, sheet_name='联合模型', index=False)
    sg.to_excel(w, sheet_name='亚组交互', index=False)
print()
print('saved 升级分析结果.xlsx')
