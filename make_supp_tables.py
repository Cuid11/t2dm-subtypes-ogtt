# -*- coding: utf-8 -*-
import pandas as pd

def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'

# ---------- S1 敏感性分析 ----------
s1 = pd.read_excel('敏感性分析汇总.xlsx', index_col=0)
S1_LABEL = {
    '主分析(病程≤1月)': 'Primary analysis (duration ≤1 month, complete OGTT)',
    'S2 排除其他抗体阳性(n=326)': 'Excluding other-antibody-positive patients',
    'S5 排除病程=0(n=288)': 'Excluding zero-month duration',
    'S1 初发标记口径(n=461)': 'Physician-flag definition of newly diagnosed',
}
def ev(rr):
    return rr + (rr * (rr - 1)) ** 0.5 if rr > 1 else float('nan')
EV = {'主分析(病程≤1月)': (2.883, 1.067), 'S2 排除其他抗体阳性(n=326)': (3.42, 1.22),
      'S1 初发标记口径(n=461)': (4.56, 2.02)}
rows1 = []
for k, r in s1.iterrows():
    e = EV.get(k)
    es = f'{ev(e[0]):.2f} (lower CI {ev(e[1]):.2f})' if e else '—'
    rows1.append([S1_LABEL.get(k, k), str(int(r['n'])), r['OR'], fmt_p(r['p']), es])
tS1 = pd.DataFrame(rows1, columns=['Analysis', 'n', 'OR (95% CI), SIRD/MOD-like vs hyperglycaemic', 'P value', 'E-value (lower CI bound)'])

# ---------- S2 三层校正 OR ----------
d = pd.read_excel('logistic_OR结果.xlsx')
OUT_EN = {'脂肪肝': 'Fatty liver', '颈动脉斑块': 'Carotid plaque',
          'DPN(≥2条神经)': 'DPN (≥2 nerves)', '糖尿病视网膜病变': 'Diabetic retinopathy'}
SUB_EN = {'SIDD样(胰岛素缺乏)': 'SIDD-like', 'SIRD/MOD样(肥胖高IR)': 'SIRD/MOD-like', 'MD样(年长温和)': 'MD-like'}
rows2 = []
for out, g in d.groupby('结局', sort=False):
    for sub, gg in g.groupby('亚型', sort=False):
        row = [OUT_EN[out] + ('' if sub != 'SIDD样(胰岛素缺乏)' else ''), SUB_EN[sub]]
        for m in ['M1粗模型', 'M2年龄性别', 'M3完全校正']:
            r = gg[gg['模型'] == m].iloc[0]
            row.append(f"{r['OR']:.2f} ({r['low']:.2f}–{r['high']:.2f})")
            row.append(fmt_p(r['p']))
        row.append(str(int(gg.iloc[0]['n'])))
        rows2.append(row)
tS2 = pd.DataFrame(rows2, columns=['Outcome', 'Subtype (vs hyperglycaemic, reference)',
                                   'M1 unadjusted, OR (95% CI)', 'P', 'M2 age+sex, OR (95% CI)', 'P',
                                   'M3 fully adjusted, OR (95% CI)', 'P', 'n'])

# ---------- S2b 简易指标 ----------
b = pd.read_excel('简易指标AUC对比.xlsx', index_col=0)
OUTB_EN = {'脂肪肝': 'Fatty liver', '颈动脉斑块': 'Carotid plaque', 'DPN(≥2条)': 'DPN (≥2 nerves)', '糖网': 'Diabetic retinopathy'}
rowsb = []
for k, r in b.iterrows():
    rowsb.append([OUTB_EN[k], f"{r['TyG']:.3f}", f"{r['TyG-BMI']:.3f}", f"{r['FLI']:.3f}",
                  f"{r['LAP']:.3f}", f"{r['NLR']:.3f}", f"{r['HOMA-IR']:.3f}", f"{r['Matsuda']:.3f}",
                  f"{r['HOMA-β']:.3f}", str(r['最佳简易指标 vs HOMA-IR']).replace(' (', ' ('), str(int(r['n范围']))])
tS2b = pd.DataFrame(rowsb, columns=['Outcome', 'TyG', 'TyG-BMI', 'FLI', 'LAP', 'NLR',
                                    'HOMA-IR', 'Matsuda', 'HOMA-β', 'Best simple index vs HOMA-IR (DeLong)', 'N'])

# ---------- S0 中介分析 ----------
m = pd.read_excel('中介分析结果.xlsx', index_col=0)
rows0 = []
for k, r in m.iterrows():
    path = (k.replace('SIRD/MOD样 vs 高糖型', 'SIRD/MOD-like vs hyperglycaemic')
             .replace('MD样 vs 高糖型', 'MD-like vs hyperglycaemic')
             .replace('脂肪肝', 'fatty liver').replace('颈动脉斑块', 'carotid plaque')
             .replace('DPN(≥2条)', 'DPN (≥2 nerves)').replace(' → ', ' → '))
    rows0.append([path, str(int(r['n'])), r['总效应TE'], r['自然间接NIE'], r['自然直接NDE'], r['介导比例']])
tS0 = pd.DataFrame(rows0, columns=['Path (exposure → mediator → outcome)', 'n',
                                   'Total effect (95% CI)', 'Natural indirect effect (95% CI)',
                                   'Natural direct effect (95% CI)', 'Proportion mediated'])

tS1.to_csv('tableS1_sensitivity.csv', index=False, encoding='utf-8-sig')
tS2.to_csv('tableS2_adjusted_OR.csv', index=False, encoding='utf-8-sig')
tS2b.to_csv('tableS2b_simple_indices.csv', index=False, encoding='utf-8-sig')
tS0.to_csv('tableS0_mediation.csv', index=False, encoding='utf-8-sig')
for t in [tS1, tS2, tS2b, tS0]:
    print(t.to_string(index=False)); print()

# ---------- docx ----------
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

def set_border(cell, edge, sz=8):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn('w:tcBorders'))
    if borders is None:
        borders = OxmlElement('w:tcBorders'); tcPr.append(borders)
    el = borders.find(qn(f'w:{edge}'))
    if el is None:
        el = OxmlElement(f'w:{edge}'); borders.append(el)
    el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), str(sz)); el.set(qn('w:color'), '000000')

def add_table(doc, t, title, note, leftcols=(0,)):
    p = doc.add_paragraph(); r = p.add_run(title); r.bold = True; r.font.size = Pt(10.5)
    tbl = doc.add_table(rows=t.shape[0] + 1, cols=t.shape[1])
    for j, c in enumerate(t.columns):
        tbl.rows[0].cells[j].text = str(c)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            tbl.rows[i + 1].cells[j].text = str(t.iat[i, j])
    for i, row in enumerate(tbl.rows):
        for j, cell in enumerate(row.cells):
            for par in cell.paragraphs:
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i > 0 and j in leftcols) else WD_ALIGN_PARAGRAPH.CENTER
                for run in par.runs:
                    run.font.size = Pt(8.5); run.font.name = 'Times New Roman'
                    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
                    if i == 0: run.bold = True
    for cell in tbl.rows[0].cells:
        set_border(cell, 'top', 12); set_border(cell, 'bottom', 8)
    for cell in tbl.rows[-1].cells:
        set_border(cell, 'bottom', 12)
    pn = doc.add_paragraph(); rn = pn.add_run(note); rn.font.size = Pt(9); rn.italic = True
    doc.add_page_break()

doc = Document()
p = doc.add_paragraph(); r = p.add_run('Supplementary Tables'); r.bold = True; r.font.size = Pt(14)
doc.add_paragraph('Data-driven subtypes of newly diagnosed, treatment-naive type 2 diabetes and their chronic complication profiles at diagnosis')
doc.add_page_break()
add_table(doc, tS1, 'Table S1. Sensitivity analyses for the SIRD/MOD-like subtype – fatty liver association',
    'Two-group contrasts (SIRD/MOD-like vs hyperglycaemic only) with fatty liver as outcome, adjusted for age, sex, smoking, hypertension and LDL-C (M3 covariates). The primary-estimate OR here (3.20) differs slightly from the four-subtype model in Table S2 (2.88) because the contrast set is restricted to the two compared subtypes. The zero-month-duration exclusion attenuates significance with reduced power, as expected.')
add_table(doc, tS2, 'Table S2. Subtype–complication associations under three adjustment tiers',
    'Logistic regression per complication with the hyperglycaemic subtype as reference. M1: unadjusted; M2: adjusted for age and sex; M3: additionally adjusted for smoking, hypertension history and LDL-C. BMI and HbA1c were not included as covariates because they define the clusters.',
    leftcols=(0, 1))
add_table(doc, tS2b, 'Table S2b. Discrimination (AUC) of simple surrogate indices versus OGTT-derived indices for each complication',
    'TyG, triglyceride-glucose index; FLI, fatty liver index; LAP, lipid accumulation product; NLR, neutrophil-to-lymphocyte ratio. AUCs below 0.5 indicate inverse direction. DeLong tests compare the best simple index with HOMA-IR for each outcome.',
    leftcols=(0, 9))
add_table(doc, tS0, 'Table S0. Counterfactual mediation analysis: fatty liver as mediator between subtype and carotid plaque / DPN',
    'G-computation with 500 bootstrap resamples. Effects are risk differences on the probability scale. All natural indirect effect confidence intervals cross 0, indicating no mediation.',
    leftcols=(0,))
# ---------- 升级补充表 S3/S4/S5 ----------
up = pd.ExcelFile('升级分析结果.xlsx')
tv = up.parse('时间外验证'); scry = up.parse('筛查转化'); sgi = up.parse('亚组交互')
tS3 = tv.rename(columns={'结局': 'Outcome', '训练集n': 'Train n', '训练集事件': 'Train events',
                         '测试集n(2026)': 'Test n (2026)', '测试集事件': 'Test events',
                         '训练集AUC': 'Train AUC', '校准斜率': 'Calibration slope'})
tS3.columns = ['Outcome', 'Train n', 'Train events', 'Test n (2026)', 'Test events', 'Train AUC',
               'Test AUC (95% CI)', 'Calibration slope', 'Brier score']
OUTC = {'颈动脉斑块': 'Carotid plaque', '脂肪肝': 'Fatty liver', 'DPN(≥2条神经)': 'DPN (≥2 nerves)'}
tS3['Outcome'] = tS3['Outcome'].map(OUTC)
tS4 = scry.rename(columns={'结局': 'Outcome', '亚型': 'Subtype/rule', '亚型患病率': 'Prevalence in subgroup',
                           '总患病率': 'Overall prevalence', '病例捕获率': 'Case capture',
                           '受检比例': 'Fraction tested', '富集倍数': 'Enrichment',
                           'NNS vs 全人群': 'NNS vs unselected'})
tS4['Outcome'] = tS4['Outcome'].replace({'颈动脉斑块': 'Carotid plaque', '脂肪肝': 'Fatty liver', 'DPN(≥1条)': 'DPN (≥1 nerve)'})
tS5 = sgi.rename(columns={'亚组': 'Subgroup', '分层': 'Stratum'})
tS3.to_csv('tableS3_temporal.csv', index=False, encoding='utf-8-sig')
tS4.to_csv('tableS4_screening.csv', index=False, encoding='utf-8-sig')
tS5.to_csv('tableS5_subgroups.csv', index=False, encoding='utf-8-sig')
add_table(doc, tS3, 'Table S3. Temporal validation of the parsimonious prediction models',
    'Logistic models refitted on LASSO-selected predictors in patients admitted through 2025 and tested in those admitted in 2026 (19 patients with missing admission dates excluded). AUC confidence intervals from 1,000 bootstrap resamples. Calibration slopes below 1 indicate overfitting. Diabetic retinopathy was not evaluable (3 events in the 2026 test set).',
    leftcols=(0,))
add_table(doc, tS4, 'Table S4. Screening-yield analysis: case capture and number needed to screen (NNS) by subtype',
    'Case capture is the proportion of all cases of the outcome occurring in the subtype; fraction tested is the share of patients with the outcome assessed who belong to the subtype. NNS is the number needed to screen to detect one case. The FLI rule uses the cohort-optimal (Youden) threshold; the conventional FLI 60-or-above threshold flagged only 3.3% of patients (sensitivity 4.4%) and is not shown as a viable rule.',
    leftcols=(0, 1))
add_table(doc, tS5, 'Table S5. Subgroup analyses of the SIRD/MOD-like – fatty liver association with interaction tests',
    'Two-group contrasts (SIRD/MOD-like vs hyperglycaemic) with fatty liver as outcome, adjusted for age, sex, smoking, hypertension and LDL-C (M3 covariates), excluding the stratifying variable within strata and any covariate constant within a stratum. In patients aged ≥45 years, all eight SIRD/MOD-like patients had fatty liver (complete separation), so the stratum-specific OR and the age interaction were not estimable.',
    leftcols=(0, 1, 3))
# ---------- 分型验证补充表 S6/S7 ----------
val = pd.ExcelFile('分型验证结果.xlsx')
tS6 = val.parse('S6_bootstrap稳定性')
tS6.columns = ['Subtype', 'Mean Jaccard (1,000 bootstraps)', 'Interpretation']
tS6['Subtype'] = tS6['Subtype'].replace({'SIDD样': 'SIDD-like', 'SIRD/MOD样': 'SIRD/MOD-like',
                                          '高糖型': 'Hyperglycaemic', 'MD样': 'MD-like'})
tS6['Interpretation'] = tS6['Interpretation'].replace({'稳定(≥0.75)': 'Stable (≥0.75)',
                                                        '中等(0.6–0.75)': 'Moderate (0.60–0.75)',
                                                        '偏弱(<0.6)': 'Weak (<0.60)'})
tS7 = val.parse('S7_ANDIS互验交叉表', index_col=0)
tS7.index = ['SIDD-like', 'SIRD/MOD-like', 'Hyperglycaemic', 'MD-like']
tS7 = tS7.reset_index().rename(columns={'index': 'De novo cluster'})
add_table(doc, tS6, 'Table S6. Cluster-wise bootstrap stability of the de novo partition',
    'Non-parametric bootstrap (1,000 resamples); the full clustering pipeline was re-fitted per resample and clusters relabelled by the same signature rules. Jaccard ≥0.75 indicates a stable, well-separated cluster; 0.60–0.75 moderate stability. Overall agreement across resamples: mean adjusted Rand index 0.65 (SD 0.18).',
    leftcols=(0,))
add_table(doc, tS7, 'Table S7. Cross-classification of de novo clusters against ANDIS nearest-centroid assignments',
    'Sex-specific nearest-centroid classifier using published ANDIS z-scored centroid coordinates applied to within-cohort, sex-stratified z-standardised variables (insulin-based HOMA-1 indices). Overall four-class agreement 57.2% (Cohen\'s κ=0.42) under optimal one-to-one mapping; among de novo clusters with a direct ANDIS counterpart (excluding the hyperglycaemic cluster, n=224), agreement was 75.0% (κ=0.59). The hyperglycaemic cluster has no ANDIS counterpart: it dispersed across SIDD (46.1%), MARD (30.4%), MOD (11.3%) and SIRD (12.2%).',
    leftcols=(0,))
doc.save('supplement_tables.docx')
print('saved supplement_tables.docx')
