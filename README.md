# Cardiac risk in thalassemia: does the missing-data strategy matter?

Machine learning project based on my Bachelor's Thesis in Biomedical Engineering (Universidad
Politécnica de Madrid, in collaboration with Politecnico di Torino).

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

| Models | Test ROC-AUC |
|---|:-:|
| Missing-data strategies and classifiers in `results/` | 0.56 – 0.69 |
| XGBoost with past test results | **0.783** (CV 0.793 ± 0.057) |

- No missing-data strategy clearly wins. MICE, the slowest one (about 50 minutes), scores 0.56 – 0.63
  on the test patients.
- The best model also uses tests that are mostly missing, such as ejection fraction or left
  ventricle diameter. Each one enters as its last known value and its running mean, using only past
  records.
- At the default threshold that model finds 40% of the positive records with 43% precision, so it
  is not ready to support decisions. Its average precision (0.33) does not beat the simpler models
  (up to 0.42): it ranks patients better overall, but not at the very top of the list.

Full tables and ROC curves are in [`results/`](results).
![ROC curves](results/roc_main.png)

## Pipeline

1. **Exploration** (`eda.py`): cohort summary, missing values per feature, longest gaps and
   distributions.
2. **Clinical rules** (`clinical_rules.py`): fixed facts, persistent diagnoses, height and weight
   are copied between visits of the same patient, following the criteria of the clinicians.
3. **Split** (`data.py`): 80/20 by patient, stratified by the label of the last visit.
4. **Filtering** (`data.py`): features with more than 40% missing values are dropped, except in the
   model that uses past test results.
5. **Cleaning and features** (`features.py`): impossible zeros, dated diagnoses, BMI, disease
   duration, years since first transfusion and chelation, and one-hot encoding.
6. **Imputation** (`imputation.py`): the five strategies. For KNN, *k* is chosen among 11, 31 and
   51 by hiding 2% of the known values and measuring the reconstruction error.
7. **Models** (`modeling.py`): patient-grouped, stratified cross-validation and a final evaluation
   on the test patients.

## Design decisions

- **No target proxy.** `425.8 Heart Disease (status)` is excluded: the label is 1 exactly when that
  flag is 1 and the visit is on or after the diagnosis date. Including it raises the ROC-AUC to
  about 0.98 without any real predictive value.
- **No information from the future.** Diagnosis flags start on their occurrence date, and columns
  that describe the end of follow-up are removed.
- **KNN across patients.** A patient's own visits are excluded before the neighbour search.
- **Same inputs for every strategy**, with all parameters learned from the training patients.
- **Impossible zeros** (height, weight, values at diagnosis) are treated as missing.

## Structure

```
run_pipeline.py        command line: eda, prepare, evaluate, history, report
thalassemia/
  config.py            columns, constants and paths
  clinical_rules.py    filling rules agreed with the clinicians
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
```

Add `--include-target-proxy` to `prepare`, `evaluate` and `report` to see how much the excluded
column inflates the metrics.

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
