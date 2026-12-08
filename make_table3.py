# -*- coding: utf-8 -*-
import pandas as pd
pm = pd.read_excel('预测模型汇总.xlsx', index_col=0)
mc = pd.read_excel('模型横向对比.xlsx', index_col=0)

OUT = [
    ('Carotid plaque', '颈动脉斑块', '颈动脉斑块'),
    ('Fatty liver', '脂肪肝', '脂肪肝'),
    ('DPN (>=2 nerves)', 'DPN(≥2条神经)', 'DPN(≥2条)'),
    ('Diabetic retinopathy', '糖尿病视网膜病变', '糖网'),
]
VAR_EN = {
    '年龄': 'age', '男性': 'male sex', 'BMI': 'BMI', '腰围': 'waist circumference',
    'HbA1c': 'HbA1c', '空腹血糖': 'FPG', 'lnHOMA-IR': 'ln(HOMA-IR)',
    'lnHOMA-β': 'ln(HOMA-β)', 'HDL-C': 'HDL-C', '吸烟': 'smoking', '高血压史': 'hypertension',
}
ALG_EN = {
    'LASSO-Logistic': 'LASSO-logistic', 'Logistic(全变量)': 'full logistic',
    '随机森林': 'random forest', 'LightGBM': 'LightGBM', 'GBM': 'gradient boosting',
    'SVM-RBF': 'SVM-RBF', 'MLP神经网络': 'MLP neural network', '朴素贝叶斯': 'naive Bayes',
}

rows = []
for en, k1, k2 in OUT:
    r = pm.loc[k1]
    cvs = mc.loc[k2]
    best_alg = cvs.idxmax()
    best_cv = float(str(cvs.max()).split('±')[0])
    cvals = [float(str(v).split('±')[0]) for v in cvs]
    lo, hi = min(cvals), max(cvals)
    sel = ', '.join(VAR_EN.get(v.strip(), v.strip()) for v in str(r['入选变量']).split(','))
    rows.append([
        en,
        f"{int(r['n'])} ({int(r['事件'])}, {r['事件率']})",
        sel,
        f"{r['AUC表观']:.3f}",
        f"{r['AUC校正']:.3f}",
        f"{ALG_EN[best_alg]} ({best_cv:.3f})",
        f"{lo:.3f}–{hi:.3f}",
    ])

header = ['Outcome', 'N (events, %)', 'Predictors retained by LASSO',
          'Apparent AUC', 'Bootstrap-corrected AUC', 'Best algorithm (repeated CV-AUC)',
          'CV-AUC range, 8 algorithms']
t3 = pd.DataFrame(rows, columns=header)
t3.to_csv('table3_prediction.csv', index=False, encoding='utf-8-sig')
print(t3.to_string(index=False))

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

doc = Document()
p = doc.add_paragraph(); rr = p.add_run('Table 3. Prediction models for chronic complications at diagnosis'); rr.bold = True; rr.font.size = Pt(10.5)
tbl = doc.add_table(rows=t3.shape[0] + 1, cols=t3.shape[1])
for j, c in enumerate(t3.columns):
    tbl.rows[0].cells[j].text = str(c)
for i in range(t3.shape[0]):
    for j in range(t3.shape[1]):
        tbl.rows[i + 1].cells[j].text = str(t3.iat[i, j])
for i, row in enumerate(tbl.rows):
    for j, cell in enumerate(row.cells):
        for par in cell.paragraphs:
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i > 0 and j in (0, 2)) else WD_ALIGN_PARAGRAPH.CENTER
            for run in par.runs:
                run.font.size = Pt(9); run.font.name = 'Times New Roman'
                run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
                if i == 0: run.bold = True
for cell in tbl.rows[0].cells:
    set_border(cell, 'top', 12); set_border(cell, 'bottom', 8)
for cell in tbl.rows[-1].cells:
    set_border(cell, 'bottom', 12)
note = ('Twelve candidate predictors were considered (age, sex, BMI, waist circumference, HbA1c, fasting plasma glucose, '
        'ln(HOMA-IR), ln(HOMA-beta), ln(triglycerides), HDL-C, smoking, hypertension). Models were fitted by LASSO-logistic regression '
        'with five-fold cross-validated penalty; optimism-corrected AUCs were obtained from 300 bootstrap resamples. '
        'Algorithm benchmarking used repeated cross-validation (5-fold x 3 repeats) across eight algorithms: LASSO-logistic, full logistic, '
        'random forest, LightGBM, gradient boosting, SVM-RBF, multilayer perceptron, and naive Bayes. '
        'DPN, diabetic peripheral neuropathy; FPG, fasting plasma glucose; CV, cross-validation.')
pn = doc.add_paragraph(); rn = pn.add_run(note); rn.font.size = Pt(9); rn.italic = True
doc.save('table3_prediction.docx')
print()
print('saved table3_prediction.docx')
