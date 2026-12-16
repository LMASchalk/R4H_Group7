# AKI after vasopressor-dependent shock: cohort and models

`cohort/` builds the cohort, the outcome and the features from AmsterdamUMCdb v1.5.0 in BigQuery.
`erf/` fits the five models (three ERF variants, RuleFit, XGBoost) at observation windows of 3, 6, 9 and 12 h.
`paper/` makes Table 1 and the figures of the paper.
No patient data is included. Every file in `data_local/` is made by the scripts below; those files are patient-level
and are never shared or handed in.

## 1. Cohort (run from `cohort/`)

Install `requirements.txt`, sign in with an account registered for AmsterdamUMCdb
(`gcloud auth application-default login`) and set `BQ_PROJECT` (billing project) and `BQ_DATASET` (a dataset of
your own; it receives one table, the cohort that the feature extracts join to). Every query is dry-run first and
refused above 15 GiB. With `--dry-run` the scripts print the size each query would read and download nothing;
`features.py --extract --dry-run` still uploads the cohort table first, because the extract queries join to it.

```
python shock_cohort.py          # data_local/shock_cohort.parquet
python aki_outcome.py           # data_local/cohort_12h.parquet
python features.py --extract    # uploads the cohort, data_local/extracts/*.parquet
python features.py --compute    # data_local/features/features_{3,6,9,12}h.parquet
```

| Script | What it does |
|---|---|
| `shock_cohort.py` | ICU stays (care site Intensive Care) of at least 6 h with a vasopressor episode of at least 1 h. A vasopressor row counts when it is intravenous, inside the stay, longer than 1 min, with a dose above 0, and for dopamine above 5 µg/kg/min. Rows at most 60 min apart form one episode; t0 is the start of the first episode. |
| `aki_outcome.py` | KDIGO stage per measurement from creatinine (ratio to the baseline, or a rise of 26.5 µmol/L within 48 h), urine output (below 0.5 mL/kg/h for 6 or 12 h, below 0.3 for 24 h, none for 12 h) and RRT; stages from before t0 - 7 days do not count. Outcome at the 12 h landmark: 0 no AKI, 1 AKI in (t0 + 12 h, t0 + 72 h], 2 AKI later, 3 AKI by t0 + 12 h or no stage (excluded). |
| `features.py` | the model variables per admission for the window [t0, t0 + h): MAP, urine output, creatinine and eGFR, lactate, norepinephrine equivalent, inotropes, HES, nephrotoxins, therapeutic antibiotics, age, CVP, chloride. The baseline creatinine comes from the 30 days before ICU admission (else the first ICU value), the latest creatinine from ICU admission up to t0 + h, and drug exposures count from t0 - 48 h. |
| `items/` | the AmsterdamUMCdb items behind each variable |

## 2. Models (run from `erf/`)

```
pip install -e .
```

The data are read from `../data_local/` (or from `ERF_DATA_DIR`): `cohort_12h.parquet`,
`features/features_{3,6,9,12}h.parquet` and `extracts/measurement.parquet` (creatinine for `cr_chg48`); section 3 also
reads `split_aki_balanced_12h.csv`.

Five models at 3, 6, 9 and 12 h on one cohort (the 12 h landmark cohort), patient-level 5-fold cross-validation,
then the report and a check that the outputs are aggregated only:

```
python experiment/run.py                     # deaths without AKI by t0 + 72 h count as no AKI (main analysis)
python experiment/run.py --deaths exclude --out results_windows_deaths_excluded   # sensitivity analysis
python experiment/report.py                  # REPORT.md, summary.csv and calibration_pooled.csv in results_windows
python experiment/report.py --results results_windows_deaths_excluded
python experiment/privacy.py results_windows
```

| File | What |
|---|---|
| `src/expertrulefit/` | the ERF model: XGBoost rules (`ensembles.py`, `intrees.py`), rule language (`rules.py`), glmnet path and cv (`glmnet.py`, `_lognet.py`), fit (`erf.py`), scikit-learn estimator (`estimator.py`) |
| `experiment/run.py` | the five models, cross-validation, final fits on all admissions |
| `experiment/load.py`, `labels.py` | features per window, landmark labels |
| `experiment/expert_knowledge.py` | the final expert term list (drops, replacements, additions, the 3 h swap) |
| `experiment/metrics.py`, `report.py`, `privacy.py` | metrics, report with figures, output check |
| `experiment/split.py`, `heldout.py` | the held-out test (section 3) |
| `rules/expert_rules.csv` | the expert rule list |

## 3. Held-out test (run from `erf/`)

The comparison with the LSTM uses one fixed split, the same for every model: 80% development and 20% test, grouped by
patient and with the same share of AKI in every part (35.4%). Inside the development part, a 70/10 train/validation
cut is used by the LSTM. The five models are fitted once per window on the development part (seed 2026) and scored
once on the 949 test admissions. The script refuses to write into a folder that already holds results.

```
python experiment/split.py      # data_local/split_aki_balanced_12h.csv (row-level, never shared)
python experiment/heldout.py    # results_heldout/: summary.csv, calibration.csv, terms and expert-term status at 12 h
```

`summary.csv` holds, per model and window:
- AUROC, AUPRC, Brier score, calibration slope and intercept;
- accuracy, precision, recall and F1 at a fixed cut-off of 0.5;
- 95% confidence intervals from 2,000 bootstrap samples drawn by patient;
- the paired AUROC difference against ERF.

## 4. Paper tables and figures (run from the package root)

```
python paper/table1.py                                     # paper/output/table1.md
python paper/fig1_timeline_flow.py                         # time design and flow of admissions
python paper/fig2_windows_calibration.py [results folder]  # AUROC by window and calibration at 12 h
python paper/violins.py                                    # raw values and % missing per variable, yes/no inputs
```

`fig2_windows_calibration.py` reads `erf/results_windows/` after `experiment/report.py`. Add `exclude` to `table1.py`
or `fig1_timeline_flow.py` for the sensitivity analysis with deaths excluded. `plot_style.py` holds the colours and
the violin shape. All outputs are aggregated; counts from 1 to 19 are not shown.
