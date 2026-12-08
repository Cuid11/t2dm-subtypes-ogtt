# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_pickle('_clustered.pkl')
ORDER = ['SIDD样(胰岛素缺乏)', 'SIRD/MOD样(肥胖高IR)', '高糖型(β相对不足)', 'MD样(年长温和)']
EN = {'SIDD样(胰岛素缺乏)': 'SIDD-like', 'SIRD/MOD样(肥胖高IR)': 'SIRD/MOD-like', '高糖型(β相对不足)': 'Hyperglycaemic', 'MD样(年长温和)': 'MD-like'}
df['亚型'] = pd.Categorical(df['亚型'], categories=ORDER, ordered=True)

COL = {
    'age': '【年龄】', 'sex': '男', 'smoke': '【吸烟史】 0=否 1=是',
    'htn': '【高血压史】 0=否 1=是', 'bmi': 'BMI_c', 'waist': '【腰围】 cm',
    'sbp': '【收缩压】 max', 'dbp': '【舒张压】 max',
    'hba1c': 'HbA1c_c', 'fpg': '【OGTT】 0分血糖',
    'homa_ir': 'HOMA_IR', 'homa_b': 'HOMA_B', 'matsuda': 'Matsuda',
    'auc_g': 'AUC_G', 'auc_i': 'AUC_I', 'di': 'DI',
    'tc': '【TC】 总胆固醇', 'tg': '【TG】 甘油三酯',
    'hdl': '【HDL-C】', 'ldl': '【LDL-C】',
}

def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'

def continuous(key, kind):
    x = pd.to_numeric(df[COL[key]], errors='coerce')
    groups = [x[df['亚型'] == g].dropna() for g in ORDER]
    if kind == 'mean':
        cells = [f'{g.mean():.1f} +/- {g.std(ddof=1):.1f}' for g in groups]
        p = stats.f_oneway(*groups).pvalue
        tot = f'{x.mean():.1f} +/- {x.std(ddof=1):.1f}'
    else:
        cells = [f'{g.median():.1f} ({g.quantile(.25):.1f}-{g.quantile(.75):.1f})' for g in groups]
        p = stats.kruskal(*groups).pvalue
        tot = f'{x.median():.1f} ({x.quantile(.25):.1f}-{x.quantile(.75):.1f})'
    return [tot] + cells + [fmt_p(p)]

def categorical(key):
    x = pd.to_numeric(df[COL[key]], errors='coerce')
    if key in ('htn', 'smoke'):
        x = (x > 0).astype(float).where(x.notna())
    groups = [x[df['亚型'] == g].dropna() for g in ORDER]
    cells = [f'{int((g == 1).sum())}/{len(g)} ({(g == 1).mean() * 100:.1f})' for g in groups]
    tab = pd.crosstab(df['亚型'], (x == 1))
    p = stats.chi2_contingency(tab).pvalue
    xt = x.dropna()
    tot = f'{int((xt == 1).sum())}/{len(xt)} ({(xt == 1).mean() * 100:.1f})'
    return [tot] + cells + [fmt_p(p)]

rows1 = [['n', str(len(df))] + [str(int((df['亚型'] == g).sum())) for g in ORDER] + ['']]
spec = [
    ('Age, years', 'age', 'mean'),
    ('Male sex, n/N (%)', 'sex', 'cat'),
    ('Current smoking, n/N (%)', 'smoke', 'cat'),
    ('History of hypertension, n/N (%)', 'htn', 'cat'),
    ('BMI, kg/m2', 'bmi', 'mean'),
    ('Waist circumference, cm', 'waist', 'mean'),
    ('Systolic BP, mmHg', 'sbp', 'mean'),
    ('Diastolic BP, mmHg', 'dbp', 'mean'),
    ('HbA1c, %', 'hba1c', 'mean'),
    ('Fasting plasma glucose, mmol/L', 'fpg', 'mean'),
    ('HOMA-IR, median (IQR)', 'homa_ir', 'med'),
    ('HOMA-B, median (IQR)', 'homa_b', 'med'),
    ('Matsuda index, median (IQR)', 'matsuda', 'med'),
    ('Glucose AUC0-180, mmol/L*min', 'auc_g', 'mean'),
    ('Insulin AUC0-180, mU/L*min, median (IQR)', 'auc_i', 'med'),
    ('Disposition index, median (IQR)', 'di', 'med'),
    ('Total cholesterol, mmol/L', 'tc', 'mean'),
    ('Triglycerides, mmol/L, median (IQR)', 'tg', 'med'),
    ('HDL-C, mmol/L', 'hdl', 'mean'),
    ('LDL-C, mmol/L', 'ldl', 'mean'),
]
for label, key, kind in spec:
    vals = categorical(key) if kind == 'cat' else continuous(key, kind)
    rows1.append([label] + vals)

df['any'] = np.nan
m = df[['DPN', '斑块', '脂肪肝', '糖网']].notna().any(axis=1)
df.loc[m, 'any'] = (df.loc[m, ['DPN', '斑块', '脂肪肝', '糖网']] == 1).any(axis=1).astype(float)

def comp(colname):
    x = df[colname]
    groups = [x[df['亚型'] == g].dropna() for g in ORDER]
    cells = [f'{int(g.sum())}/{len(g)} ({g.mean() * 100:.1f})' for g in groups]
    tab = pd.crosstab(df['亚型'], x)
    p = stats.chi2_contingency(tab).pvalue
    xt = x.dropna()
    tot = f'{int(xt.sum())}/{len(xt)} ({xt.mean() * 100:.1f})'
    return [tot] + cells + [fmt_p(p)]

rows2 = [
    ['Diabetic peripheral neuropathy (>=1 nerve), n/N (%)'] + comp('DPN'),
    ['Diabetic peripheral neuropathy (>=2 nerves), n/N (%)'] + comp('DPN_2条以上'),
    ['Carotid plaque, n/N (%)'] + comp('斑块'),
    ['Fatty liver (ultrasonography), n/N (%)'] + comp('脂肪肝'),
    ['Diabetic retinopathy (fundus grade >=1), n/N (%)'] + comp('糖网'),
    ['Any of the four complications, n/N (%)'] + comp('any'),
]

header = ['Characteristic', 'Overall (n=339)'] + [f'{EN[g]} (n={int((df["亚型"] == g).sum())})' for g in ORDER] + ['P value']
t1 = pd.DataFrame(rows1, columns=header)
t2 = pd.DataFrame(rows2, columns=['Complication'] + header[1:])
t1.to_csv('table1_baseline.csv', index=False, encoding='utf-8-sig')
t2.to_csv('table2_complications.csv', index=False, encoding='utf-8-sig')
print(t1.to_string(index=False))
print()
print(t2.to_string(index=False))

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

def add_three_line_table(doc, df_tbl, title, note):
    p = doc.add_paragraph(); r = p.add_run(title); r.bold = True; r.font.size = Pt(10.5)
    tbl = doc.add_table(rows=df_tbl.shape[0] + 1, cols=df_tbl.shape[1])
    for j, c in enumerate(df_tbl.columns):
        tbl.rows[0].cells[j].text = str(c)
    for i in range(df_tbl.shape[0]):
        for j in range(df_tbl.shape[1]):
            tbl.rows[i + 1].cells[j].text = str(df_tbl.iat[i, j])
    for i, row in enumerate(tbl.rows):
        for j, cell in enumerate(row.cells):
            for par in cell.paragraphs:
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i > 0 and j == 0) else WD_ALIGN_PARAGRAPH.CENTER
                for run in par.runs:
                    run.font.size = Pt(9); run.font.name = 'Times New Roman'
                    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
                    if i == 0: run.bold = True
    for cell in tbl.rows[0].cells:
        set_border(cell, 'top', 12); set_border(cell, 'bottom', 8)
    for cell in tbl.rows[-1].cells:
        set_border(cell, 'bottom', 12)
    pn = doc.add_paragraph(); rn = pn.add_run(note); rn.font.size = Pt(9); rn.italic = True
    doc.add_paragraph()

doc = Document()
add_three_line_table(doc, t1, 'Table 1. Baseline characteristics overall and by data-driven subtype',
    'Data are mean +/- SD, median (IQR), or n/N (%). P values from one-way ANOVA (mean +/- SD), Kruskal-Wallis test (median [IQR]), or chi-square test (categorical). OGTT-derived indices were computed from treatment-naive five-point OGTT. SIDD-like, severe insulin-deficient-like; SIRD/MOD-like, severe insulin-resistant/obesity-like; MD-like, mild age-related-like; BP, blood pressure; IQR, interquartile range; AUC, area under the curve.')
doc.add_page_break()
add_three_line_table(doc, t2, 'Table 2. Prevalence of chronic complications at diagnosis by data-driven subtype',
    'N varies by outcome owing to test availability (nerve conduction study n=266; carotid ultrasonography n=298; hepatic ultrasonography n=310; fundus grading n=190). "Any" is computed among patients with at least one outcome assessed (n=331). P values from chi-square tests across the four subtypes.')
doc.save('tables1_2.docx')
print()
print('saved tables1_2.docx')
