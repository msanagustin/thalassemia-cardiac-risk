# Cardiac risk in thalassemia: does the missing-data strategy matter?

Code of my Bachelor's Thesis in Biomedical Engineering (Universidad Politécnica de Madrid, in
collaboration with Politecnico di Torino).

Heart complications are the main cause of death in patients with thalassemia, and their clinical
records are full of gaps. This project compares five ways of handling missing data and three
classifiers on a longitudinal registry of 287 patients and 313,802 records.

| Missing-data strategy | Logistic Regression | Random Forest | XGBoost |
|---|:-:|:-:|:-:|
| None (native NaN support) | | | ✓ |
| Median | ✓ | ✓ | ✓ |
| Linear interpolation per patient | ✓ | ✓ | ✓ |
| KNN across patients | ✓ | ✓ | ✓ |
| MICE (extra-trees) | ✓ | ✓ | ✓ |

## Results

Test ROC-AUC on 58 patients never used for training:

| | Thesis (with the leaking column) | Corrected |
|---|:-:|:-:|
| Range over strategies and models | 0.972 – 0.992 | 0.57 – 0.69 |
| XGBoost with past test results | – | **0.783** (CV 0.793 ± 0.057) |

- Without the leaking column the task is much harder, and no missing-data strategy clearly wins.
- The best corrected model adds what the thesis had discarded: tests that are mostly missing, such
  as ejection fraction or left ventricle diameter. Each one enters as its last known value and its
  running mean, using only past records.
- At the default threshold that model finds 40% of the positive records with 43% precision, so it
  is not ready to support decisions. Its average precision (0.33) does not beat the simpler models
  (up to 0.42): it ranks patients better overall, but not at the very top of the list.

The corrected MICE run is still being computed and is not in the table yet.

Full tables and ROC curves are in [`results/`](results).
![ROC curves of the corrected study](results/roc_corrected.png)

## What changed since the thesis

While cleaning the code for publication I reviewed the whole pipeline and corrected these errors:

1. **Target leakage.** The registry column `425.8 Heart Disease (status)` was used as a predictor.
   It is constant per patient, and the label is 1 exactly when that flag is 1 and the visit is on
   or after the diagnosis date. The thesis results (test ROC-AUC 0.972 to 0.992) came mostly from
   this column.
2. **Diagnoses known before they happened.** The other diagnosis flags were also constant per
   patient. They now start on their occurrence date. Columns that describe the end of follow-up
   (vital status, remaining years, last HCV-RNA, current therapies) were removed.
3. **KNN had no neighbours.** Visits of the same patient were discarded *after* the search, and
   they filled nearly all of it, so 97–99% of rows fell back to the mean. They are now excluded
   before searching.
4. **Unequal inputs.** One-hot encoded data was generated but never reached the models, and dates
   became constants in some strategies only. Every strategy now receives the same features.
5. **Smaller fixes.** Impossible zeros (height, weight, values at diagnosis) are treated as
   missing, and the linear strategy no longer uses test-set medians.

## Structure

```
run_pipeline.py        command line: eda, prepare, evaluate, history, report
reproduce_thesis.py    original pipeline, to check the thesis results
thalassemia/
  config.py            columns, constants and paths
  data.py              loading, patient-level split, missingness filter
  features.py          cleaning, dated diagnoses, clinical features, encoding
  imputation.py        the five missing-data strategies
  modeling.py          classifiers and evaluation
  eda.py               cohort summary and plots
tests/                 tests on synthetic data
results/               aggregate metrics and ROC curves
```

## Usage

```bash
pip install -r requirements.txt
python -m pytest

python run_pipeline.py eda      --data data/registry.xlsx
python run_pipeline.py prepare  --data data/registry.xlsx
python run_pipeline.py evaluate --strategy simple    # none, simple, linear, knn, mice
python run_pipeline.py history  --data data/registry.xlsx
python run_pipeline.py report

python reproduce_thesis.py --data data/registry.xlsx  # original results, errors included
```

Add `--include-target-proxy` to `prepare`, `evaluate` and `report` to see what the leaking column
does to the corrected pipeline.

## Data

The registry contains clinical data and **is not included**. The tests run on synthetic data. To
use your own registry you need one row per record with `Identifier`, `Date` and `new_label`; the
remaining column names are in `thalassemia/config.py`.

## Limitations

- The label marks visits after a heart disease diagnosis, so the models detect existing disease
  rather than anticipate it. Predicting events one or three years ahead is the natural next step.
- Only 54 patients have a cardiac event, 11 of them in the test set, so test metrics are uncertain.
- Metrics are computed per record, and patients with more records weigh more.
- Imputers are fitted on the full training set before cross-validation, so CV scores may be
  slightly optimistic. The test set is never used for fitting.
- Linear interpolation uses later visits of the same patient, so it is a retrospective method.
- Research code, not intended for clinical use.

## Author

Mauro San Agustín Alonso · [LinkedIn](https://www.linkedin.com/in/maurosanagustin)
