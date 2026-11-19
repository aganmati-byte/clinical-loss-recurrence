# Beyond aggregate performance: simplification routes and recurrent missed detections in supervised machine learning applied to clinical data

Abdelilah Ganmati and Davide Chicco (manuscript in preparation).

Lightweight versions of machine learning classifiers are usually accepted when their aggregate performance stays close
to that of the full model. We ask **which** positive data samples a lighter classifier stops detecting, and whether
different ways of simplifying it lose the **same** data samples. We compare a 128-tree Random Forest with four
simplification routes (fewer trees, shallower trees, four clinical variables, logistic regression) and with full retraining,
on four public clinical datasets (Diabetes 130, SUPPORT2, PhysioNet 2012, GUSTO-I), over 30 random splits and a 10% alert budget.

## Repository structure

We organized this repository following W. S. Noble, *A quick guide to organizing computational biology projects*,
PLoS Computational Biology 5(7): e1000424, 2009.

```
doc/        locked protocol; paper/ (manuscript, added after submission)
data/       no raw data; one dated folder with one README per dataset (source, reference, records)
src/        notebook builders and the cross-split recurrence (ICC) estimator
bin/        Colab notebooks in run order and scripts that build the figures and audits
results/    notebook.md (dated lab notebook) and one dated folder per experiment, each with a README
```

## How to reproduce

The notebooks run on Google Colab; data and results are stored on Google Drive under `MyDrive/CHICCO_MEGA_RESEARCH/`.
Each notebook resumes automatically after an interruption.

| Step | File | What it does |
|---|---|---|
| 1 | `bin/01_main_analysis_L3_V3.ipynb` | Downloads the datasets, runs the 30 splits under the locked protocol, saves per-split results |
| 2 | `bin/02_manuscript_outputs.ipynb` | Builds the tables, the recurrence (ICC) analysis and the figures from the saved results |
| 3 | `bin/03_make_figures.py` | Redraws the figures of the article from the aggregate tables |
| 4 | `bin/04_audit_support2_day3.py` | Timing audit of SUPPORT2 in-hospital deaths (read-only) |

`bin/exploratory/` contains the earlier exploratory analyses that motivated the hypotheses (not part of the confirmatory run).

## Map from the article to the files

| Article | File |
|---|---|
| Table 1 (datasets) | `data/2026-11-18/*/README.md` |
| Table 2 (classification performance) and Figure 1 (MCC) | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_1_performance_10_metrics_and_costs.csv` |
| Table 3 (prespecified contrasts H1-H3) and Figures 2-3 | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_2_H1_H2_contrasts.csv`, `TABLE_3_H3_predictability.csv` |
| Sources of recurrence | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_4_decomposition.csv` |
| Table 4 (recurrence across trainings) and Figure 4 (ICC) | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_5_icc_recurrence_exploratory.csv` |
| ICC sensitivity and negative control | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_S_icc_all_margins.csv`, `TABLE_S_icc_negative_control.csv` |
| Clinical subgroups | `results/2026-11-18_L3_V3_FULL/CLINICAL_subgroups_SUMMARY.csv` |
| Alert-rate eligibility and matching audit | `results/2026-11-18_L3_V3_FULL/AUDIT_alert_budget_validation.csv`, `AUDIT_matching_and_infeasibility.csv` |
| Gradient boosting (secondary experiment) | `results/2026-11-18_L3_V3_FULL/BOOSTING_secondary.csv` |
| Protocol and decision rules | `doc/PROTOCOL_LOCK_L3_V3_2026-11-18.json` |

## Software

- Python 3.13 (Google Colab)
- scikit-learn 1.6.1
- NumPy 2.4.6
- pandas 2.2.3
- SciPy, matplotlib, plotnine, ucimlrepo

Exact versions of each run are recorded in the `MANIFEST.json` of each results folder.

## Status

The analysis of recurrence across independent trainings (ICC) is exploratory. An audit of this estimator, under a protocol
fixed before execution, is in progress; its results will be added to `results/` and `doc/`, whatever their direction.

## Licence

MIT License (see `LICENSE`).

## Contact

Davide Chicco (corresponding author): davidechicco@davidechicco.it
Abdelilah Ganmati
