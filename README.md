# Recurrent missed detections across random forest simplification strategies in clinical prediction

Abdelilah Ganmati and Davide Chicco — manuscript submitted to PeerJ Computer Science (ID 154375).

- Source code: https://github.com/aganmati-byte/clinical-loss-recurrence
- Original archived version: https://doi.org/10.5281/zenodo.24565831
- Code license: MIT (see `LICENSE` in the source repository).

## Description

This project investigates whether different strategies for simplifying or replacing a Random Forest repeatedly miss the same reference-detected positive instances in clinical prediction, beyond decision margin and ordinary retraining. A 128-tree reference forest is compared with tree thinning, depth reduction, four-variable forests, logistic regression, and full-forest retraining. The main experiment uses 30 repeated train–validation–test splits per dataset. The subsequent across-training recurrence analysis is exploratory; it was audited under a separately frozen protocol.

## Dataset information

The datasets are obtained from their original sources; raw clinical records and individual prediction files are not redistributed in this repository or the supplemental aggregate archive. The main notebook contains download and preparation routines. See the dataset-specific README files under `data/2026-11-18/` in the repository and Section 2 and Supplemental Article S1 (Section S7) of the manuscript for predictor definitions, exclusions and provenance. Users must comply with the original data providers' access and reuse terms.

| Dataset | Source | Records analyzed | Clinical variables | Outcome |
|---|---|---:|---:|---|
| Diabetes 130 | [UCI 296](https://archive.ics.uci.edu/dataset/296) | 99,343 | 18 | Readmission within 30 days |
| SUPPORT2 | [UCI 880](https://archive.ics.uci.edu/dataset/880) | 9,105 | 29 | In-hospital death (`hospdead`) |
| PhysioNet/CinC Challenge 2012 | [PhysioNet, sets A and B](https://physionet.org/content/challenge-2012/1.0.0/) | 8,000 | 41 | In-hospital death |
| GUSTO-I | [predtools R package, data/gusto.rda](https://github.com/resplab/predtools/blob/4d90f59/data/gusto.rda) | 40,830 | 24 | Death within 30 days |

Diabetes records are hospital encounters, grouped by patient for splitting; PhysioNet records are ICU stays, with 80 derived model inputs from 41 clinical variables. SUPPORT2 and GUSTO-I contain one record per patient. The SUPPORT2 day-3 predictor timing limitation is documented in the manuscript. The expected cohort counts above refer to the prepared analysis cohorts, not necessarily the original downloaded file sizes. The main-run `MANIFEST.json` records data provenance and available hashes; the GUSTO-I downloader uses the repository's raw URL, so verify the recorded hash if the upstream source changes.

## Code information

The following paths are relative to the full GitHub source repository (the supplemental aggregate ZIP contains only documentation and aggregate results, not the executable notebooks).

| File or directory | Role |
|---|---|
| `bin/01_main_analysis_L3_V3.ipynb` | Data acquisition, preparation, main analysis, sensitivity blocks and checkpointed per-split outputs |
| `bin/02_manuscript_outputs.ipynb` | Classification metrics, exploratory recurrence analysis, manuscript tables and figures |
| `bin/03_make_figures.py` | Redraws figures from aggregate CSV tables |
| `bin/04_audit_support2_day3.py` | Read-only SUPPORT2 outcome-timing audit |
| `bin/exploratory/` | Earlier analyses that motivated the hypotheses; not part of the locked full run |
| `src/` | Notebook builders and recurrence estimator |
| `src/icc_audit/` | Recurrence estimator audit and bootstrap coverage simulation |
| `doc/PROTOCOL_LOCK_L3_V3_2026-11-18.json` | Protocol frozen before the main full run |
| `doc/ICC_AUDIT_PROTOCOL_v1.3.md` | Separate protocol for the exploratory recurrence audit |
| `results/2026-11-18_L3_V3_FULL/` | Main-run aggregate results and manifest |
| `results/2026-11-18_MANUSCRIPT_OUTPUTS/` | Manuscript tables and supporting aggregate results |
| `results/2026-11-19_ICC_AUDIT/` | Recurrence audit estimates and simulation results |
| `results/notebook.md` | Dated laboratory notebook |

## Requirements and computing infrastructure

The recorded full run used Google Colaboratory on an x86-64 Linux virtual machine. The main-run manifest records `Linux-6.6.159+-x86_64-with-glibc2.39`, Python 3.13.18, scikit-learn 1.6.1, NumPy 2.4.6, and pandas 2.2.3. The model implementations are CPU-based; Random Forest fitting uses scikit-learn's `n_jobs=-1` setting to use the available processors. A GPU is not required. The exact CPU model, number of logical processors and RAM allocated to the original runtime were not recorded in the available execution manifest. Colab hardware allocations can vary; timing measurements should be interpreted in this context.

Additional dependencies are SciPy, matplotlib, plotnine and ucimlrepo, as listed in `requirements.txt`. Install the dependencies with `pip install -r requirements.txt` in a suitable Python environment. Internet access is needed for initial dataset acquisition and dependency installation. Google Drive access is needed for the default Colab workflow. The notebook has a built-in R data reader for GUSTO-I; an R installation is not needed. The recorded package versions and configuration are in `results/2026-11-18_L3_V3_FULL/MANIFEST.json`; versions not recorded there are not claimed to be pinned.

## Usage instructions

### A. Inspect the published aggregate results without training

1. Download or clone the source repository (`git clone https://github.com/aganmati-byte/clinical-loss-recurrence.git`) or extract Supplemental Data S1.
2. Open the CSV files in the three dated results directories using a spreadsheet program or pandas (`pd.read_csv(path)`). In the supplemental ZIP these directories are under `Supplemental_Data_S1/results/`.
3. Use the file map below to locate the outputs supporting each table and figure. The aggregate CSVs do not contain the individual-level predictions required to recalculate recurrence from scratch.

### B. Reproduce the main model-fitting and manuscript-output pipeline

1. Open `bin/01_main_analysis_L3_V3.ipynb` in Google Colab. Select a CPU runtime and authorize mounting your own Google Drive. Set `MODE = 'FULL'` in the user configuration cell (the distributed notebook defaults to `SMOKE_TEST`, which uses synthetic data and is only a technical test). Keep the other protocol settings unchanged, including the four datasets and PhysioNet sets A and B. Use a clean working directory or compatible checkpoints from the same locked protocol.
2. Run all cells. The notebook uses `MyDrive/CHICCO_MEGA_RESEARCH/`, with `data/raw/`, `data/prepared/` and `results/`. The full run writes to `results/L3_ROUTES_20261118_V3_FULL/`, including private `splits/` outputs, a protocol lock and `MANIFEST.json`. The checkpoint mechanism resumes completed work when rerun with the same settings. The optional Stage A comparison requires earlier L2 results and is skipped if they are absent; it is not required for the main L3 analysis. Do not enable external validation for reproducing this article.
3. Verify that the full-run manifest has `status: complete`, `mode: FULL`, no skipped datasets, the expected cohort definitions, and 30 completed splits per dataset. Check the cohort counts before interpreting results; the loader can continue if a dataset or PhysioNet set is unavailable, so a partial run is not equivalent to the reported study. Check the stored protocol against `doc/PROTOCOL_LOCK_L3_V3_2026-11-18.json`.
4. Open `bin/02_manuscript_outputs.ipynb` and run all cells using the same Drive root. It reads the completed full-run split files and writes `results/MANUSCRIPT_OUTPUTS_20261118/`. The optional independent-reference audit directory is used if available. Retain the output manifest and compare aggregate CSV values with the archived results; the archive uses dated directory names that differ from the working Drive directory names.
5. To regenerate the figures from archived aggregate tables without fitting models, use `bin/03_make_figures.py`: place the manuscript-output CSVs in `MyDrive/CHICCO_MEGA_RESEARCH/results/MANUSCRIPT_OUTPUTS_20261118/` or edit its `OUT` path to the directory holding these CSVs. Run the script in Colab (e.g. as a code cell); it writes to `figures_q1/`. To reproduce the SUPPORT2 timing audit, run `bin/04_audit_support2_day3.py` separately (requires access to UCI).

For local execution of the main and manuscript-output notebooks, set the environment variable `CHICCO_LOCAL_DRIVE_ROOT` to an absolute writable folder with the same working directory structure, install the requirements, and run the notebooks in a compatible Jupyter environment. The standalone figure script also requires changing its hard-coded `OUT` path for local execution. Do not publish the generated patient-level files; retain them in a location permitted by the data providers.

### C. Reproduce the subsequent ICC audit

After regenerating the main split files, use `src/icc_audit/`. The audit is described in `doc/ICC_AUDIT_PROTOCOL_v1.3.md` and the audit results README. Set `FULL_SPLITS` to the absolute path of the completed run's `splits/` directory and `DIABETES_CSV` to the absolute path of the original Diabetes 130 CSV (`diabetic_data.csv`), needed to reconstruct patient clusters. In a writable working copy of `src/icc_audit/`, run:

```bash
python run_real.py
python sim.py 0 1
python summarize.py
```

The first script regenerates the observed recurrence estimates and resampling contrasts. The simulation script with arguments `0 1` processes all 64 dataset–route–scenario combinations (1000 simulations per combination by default, 500 bootstrap resamples per simulation). It is computationally intensive. The last script aggregates the simulation outputs. The archived audit tables can be inspected without rerunning this simulation. Keep the original protocol and input grouping definitions unchanged.

## Methodology

1. Acquire the clinical datasets and prepare predictors and outcomes using the documented exclusions. Fit imputation, encoding and scaling on training data only.
2. Generate 30 repeated random group-disjoint splits per dataset (65% training, 15% validation, 20% test), with seeds defined by the locked protocol (`20000 + 37*s` for split index `s`). All encounters of the same Diabetes patient stay in one partition.
3. Fit the 128-tree reference model, alternative routes and retraining controls; choose model settings using training and validation data only. Tree thinning uses disjoint subsets of reference trees; depth and variable selection follow the manuscript.
4. For each model, set the threshold at the 90th percentile of validation scores. Flag all test records whose score is at or above that threshold. Eligibility for the relevant comparisons requires a 9–11% validation alert rate. The test alert rate is an observed outcome, not constrained to exactly 10%; there is no random tie-breaking. Identify lost detections among reference-detected positives.
5. Evaluate MCC, sensitivity, specificity, precision, negative predictive value, Cohen's kappa, F1, accuracy, ROC AUC and PR AUC (computed as average precision). The first eight metrics use binary test predictions; the latter two use prediction scores. Compare loss recurrence within margin groups, clinical predictability and recurrence across repeated model fittings, with the statistical procedures and multiplicity corrections described in the manuscript. The across-training recurrence analysis is exploratory; the subsequent audit is not independent clinical validation.

## Map from the manuscript to archived outputs

Paths below are relative to the source repository, or to the extracted `Supplemental_Data_S1/` folder for files present there. The dated results directories include supporting README files.

| Manuscript item | File(s) |
|---|---|
| Table 1 | `data/2026-11-18/*/README.md` (repository) |
| Table 2 and Figure 1 | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_1_performance_10_metrics_and_costs.csv` |
| Table 3 and Figures 2–3 | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_2_H1_H2_contrasts.csv`, `TABLE_3_H3_predictability.csv` (same directory) |
| Table 4 and Figure 4 | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_5_icc_recurrence_exploratory.csv` |
| Recurrence decomposition | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_4_decomposition.csv` |
| Alternative margins and negative control | `results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_S_icc_all_margins.csv`, `TABLE_S_icc_negative_control.csv` (same directory) |
| Eligibility and matching | `results/2026-11-18_L3_V3_FULL/AUDIT_alert_budget_validation.csv`, `AUDIT_matching_and_infeasibility.csv` (same directory) |
| Clinical subgroups and secondary boosting experiment | `results/2026-11-18_L3_V3_FULL/CLINICAL_subgroups_SUMMARY.csv`, `BOOSTING_secondary.csv` (same directory) |
| Supplemental Tables S8a–S9 | `results/2026-11-19_ICC_AUDIT/S8_real_by_route.csv`, `S8_real_contrasts.csv`, `S8_real_strata.csv`, `S8_coverage_raw.csv`, `S8_coverage_long.csv` (same directory) |

## Citations

Please cite the manuscript (Ganmati and Chicco, submitted to PeerJ Computer Science, ID 154375; publication citation to be added when available) and the archived software/results: https://doi.org/10.5281/zenodo.24565831.

Dataset references:

- Strack et al. (2014), Impact of HbA1c measurement on hospital readmission rates. *BioMed Research International*, 2014:781670. https://doi.org/10.1155/2014/781670
- Knaus et al. (1995), The SUPPORT prognostic model. *Annals of Internal Medicine*, 122:191–203. https://doi.org/10.7326/0003-4819-122-3-199502010-00007
- Silva et al. (2012), Predicting in-hospital mortality of ICU patients: the PhysioNet/CinC Challenge 2012. *Computing in Cardiology*, 39:245–248. http://hdl.handle.net/1721.1/93166
- The GUSTO Investigators (1993), An international randomized trial comparing four thrombolytic strategies for acute myocardial infarction. *New England Journal of Medicine*, 329:673–682. https://doi.org/10.1056/NEJM199309023291001

## License and contribution guidelines

The source code is distributed under the MIT License (see `LICENSE` in the repository). The clinical datasets retain the terms of their original providers; the software license does not grant additional rights to those data. Questions, reproducibility reports and proposed corrections may be submitted through the repository's issue tracker. Do not include clinical records or individual prediction files in public issues. Corresponding author: Davide Chicco (davide.chicco@unimib.it).
