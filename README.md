# Data-driven subtypes of newly diagnosed, treatment-naïve type 2 diabetes and their chronic complication profiles at diagnosis

Analysis code for the manuscript: *"Data-driven subtypes of newly diagnosed, treatment-naïve type 2 diabetes and their chronic complication profiles at diagnosis: a cross-sectional study with five-point OGTT phenotyping and external validation in NHANES"*.

## Overview

This repository contains the complete analysis pipeline used to:

1. Derive four data-driven T2DM subtypes (k-means, k=4) from age, BMI, HbA1c, ln(HOMA-IR) and ln(HOMA-β) in newly diagnosed, treatment-naïve T2DM (n=339) phenotyped by five-point OGTT (glucose, insulin, C-peptide at 0/30/60/120/180 min).
2. Characterise chronic complication profiles at diagnosis (fatty liver, carotid plaque, diabetic peripheral neuropathy by nerve conduction studies, diabetic retinopathy) and test adjusted subtype–complication associations.
3. Build and validate parsimonious prediction models (LASSO-logistic; bootstrap optimism correction; temporal validation; eight-algorithm benchmarking; calibration and decision-curve analysis).
4. Assess incremental value of OGTT curve-derived indices and subtype labels (DeLong test, IDI, continuous NRI), clustering robustness (k=3/5 sensitivity, Gaussian mixture, Ward hierarchical clustering) and variable attribution by exact linear SHAP.
5. Externally validate the subtype structure and the SIRD/MOD-like–fatty-liver association in an independent population-based cohort (NHANES 2007–2018, n=703).

## Data availability

**No patient-level data are included in this repository.** The datasets analysed in the study are not publicly available owing to institutional patient-privacy regulations, but are available from the corresponding author on reasonable request and with approval of the institutional ethics committee. Scripts expect a pre-processed analytic file (`_clustered.pkl`) with the variable dictionary described below; raw hospital data require the same preprocessing pipeline.

## Requirements

Python ≥3.10. Install dependencies:

```
pip install -r requirements.txt
```

## Pipeline (run order)

| Step | Script | Purpose |
|---|---|---|
| 1 | `analysis_cluster.py` | Data cleaning, OGTT-derived indices (HOMA-IR/HOMA-β, Matsuda, AUCs, disposition index), GADA exclusion, winsorised log transforms, k-means clustering (k=4, 50 initialisations), ANDIS signature labelling |
| 2 | `stability_andis.py` | Bootstrap cluster stability (Jaccard, ARI), random-seed stability, cross-classification against published ANDIS centroid coordinates |
| 3 | `make_tables.py` / `make_supp_tables.py` / `make_table3.py` | Tables 1–2 and supplement tables S0–S7 |
| 4 | `logistic_forest.py` | Three-tier adjusted logistic models (M1–M3) and forest plot |
| 5 | `sensitivity.py` | Sensitivity analyses (antibody exclusions, alternate outcome definitions) |
| 6 | `mediation_rcs.py` | Counterfactual mediation analysis (g-computation) and restricted cubic spline dose–response |
| 7 | `simple_indices.py` | Simple surrogate indices (FLI, TyG, TyG-BMI etc.) discrimination benchmarking |
| 8 | `prediction_model.py` | LASSO-logistic prediction models, bootstrap optimism-corrected AUC, calibration, decision curves, nomogram |
| 9 | `model_compare.py` | Eight-algorithm benchmarking (repeated cross-validation) |
| 10 | `incremental_value.py` | Incremental value of curve-derived indices and subtype labels: ΔAUC (DeLong), IDI, continuous NRI with bootstrap 95% CIs |
| 11 | `robustness_shap.py` | Cluster-number criteria (silhouette, GMM BIC), k=3/k=5 sensitivity, GMM/Ward concordance, exact linear SHAP attribution |
| 12 | `upgrade_analyses.py` | Temporal validation (train ≤2025 → test 2026), E-values, screening-yield analyses (case capture, NNS, Youden-optimal FLI threshold), joint conditional models (FLI × lnHOMA-IR), subgroup interactions |

Derived variables (see scripts for exact formulas): `HOMA_IR = FPG×FINS/22.5`; `HOMA_B = 20×FINS/(FPG−3.5)`; `Matsuda = 10000/√(FPG×FINS×meanG×meanI)`; `AUC_I/AUC_C` = trapezoidal area/180 min; `DI = (ΔI30/ΔG30)/HOMA_IR`; subtype labels assigned by ANDIS signature rules (lowest HOMA-β → SIDD-like; highest BMI → SIRD/MOD-like; oldest → MD-like; remainder → hyperglycaemic).

## External validation in NHANES

The `nhanes/` directory contains the external-validation pipeline (NHANES 2007–2018, fasting morning subsample):

| Script | Purpose |
|---|---|
| `nhanes/nhanes_download.py` | Download and merge NHANES cycles (glucose, insulin, HbA1c, anthropometry, medications, transient elastography) |
| `nhanes/nhanes_cohort.py` | Define the validation cohort: adults with laboratory-defined, previously undiagnosed and untreated diabetes; compute HOMA indices identically to the primary cohort |
| `nhanes/nhanes_validation.py` | Nearest-centroid projection onto the four study-cohort centroids, independent de novo k-means (ARI), and the SIRD/MOD-like–fatty-liver association (FLI ≥60; CAP-defined sensitivity analysis) |

## Manuscript figures (English-labelled)

The `fig_en/` directory contains standalone plotting scripts that regenerate the English-labelled versions of the manuscript figures from `_clustered.pkl`. They reproduce the plotting layer of the corresponding analysis scripts with English labels; the underlying data and statistics are unchanged.

| Script | Figure |
|---|---|
| `fig_en/fig1_flowchart_en.py` | Fig. 1 — study enrolment flowchart |
| `fig_en/fig2_cluster_en.py` | Fig. 2 — subtype phenotype heatmap and complication prevalence |
| `fig_en/fig3_forest_en.py` | Fig. 3 — forest plot of adjusted subtype–complication ORs |
| `fig_en/fig4_cal_dca_en.py` | Fig. 4 — calibration curves and decision-curve analysis |
| `fig_en/fig5_compare_en.py` | Fig. 5 — eight-algorithm benchmarking |
| `fig_en/fig6_nomogram_en.py` | Fig. 6 — nomogram for carotid plaque risk |
| `fig_en/figS1_simple_en.py` | Fig. S1 — surrogate-index AUC heatmap |
| `fig_en/figS2_rcs_en.py` | Fig. S2 — restricted cubic spline dose–response |
| `fig_en/figS3_robustness_en.py` | Fig. S3 — cluster robustness panels |
| `fig_en/figS4_shap_en.py` | Fig. S4 — SHAP variable-attribution panels |

## Citation

If you use this code, please cite the manuscript (citation details will be updated upon publication) and this archived release via its Zenodo DOI.

## Licence

MIT License (see `LICENSE`).
