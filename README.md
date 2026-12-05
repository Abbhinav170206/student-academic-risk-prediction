# Student academic risk prediction

Predicts, from the first 4 weeks of data, whether a student will Fail or Withdraw (OULAD).

    pip install -r requirements.txt
    python src/train.py

## Honest early-warning run
    python src/train_extended.py    # needs OULAD CSVs in data/oulad/csv

Removes the 5,055 students who had left by day 28 and adds activity, deadline,
class-rank and course-history features. Test accuracy 72.6% (baseline 55.3%),
ROC-AUC 0.795, latest cohort 69.4%. The new features added only about 0.2 points
in cross-validation. Results: `reports/metrics_extended.json`.

Dataset: https://archive.ics.uci.edu/dataset/349

## When to predict
    python src/compare_cutoffs.py

Cross-validation on training students: week 4 72.6%, week 8 76.8%, week 12 78.9% accuracy.
Details: `reports/metrics_cutoffs.json`.

## Main model: week 8
    python src/train_week8.py

Results: `reports/metrics_week8.json`. Gender, region, education, deprivation band, age band
and disability are not inputs. Use threshold 0.4 on the predicted probability
(`src/choose_threshold.py`); group error rates are in `src/fairness.py`. The week-4 scripts above are kept for comparison.

## Input data
    python src/build_dataset.py

Rebuilds the supplied dataset from the raw OULAD tables in `data/oulad/csv` and checks it:
all 37 non-key columns match, so retraining week 8 on the rebuilt file gives the same metrics.
What the columns really mean:
- activity: days 0 to 28 inclusive
- assessments: submitted days 0 to 28, deadline by day 28, with a score
- `vle_avg_clicks_per_active_day` is the mean clicks per log row, not per active day

## Layout
- `data/raw/` original dataset, never modified
- `src/data.py` loading, row-wise features, grouped splits
- `src/train.py` model selection, final evaluation
- `reports/metrics.json` results of the last run
- `models/` saved model (not committed)
- `legacy/` earlier notebook, scripts and outputs, kept for reference. Their paths are not maintained.

## Leakage and overfitting rules
- A student never appears in both training and test (or in both sides of a CV fold).
- Imputing, scaling and encoding are fitted inside each fold.
- Model and hyperparameters are chosen by CV on training data; the test set does not choose anything.
- The decision threshold is fixed at 0.5.
- `final_result` and `id_student` are never features.

## Known limitations (of `train.py`)
- Some students had already withdrawn by day 28. The dataset has no unregistration date,
  so they cannot be removed, and scores are optimistic for a true early-warning use.
  Fix: join `date_unregistration` from OULAD `studentRegistration.csv` and drop those <= 28.
- Earlier experiments on this data already looked at many test splits, so no split is truly unseen.
- Gender, region, disability, age and deprivation band are features. Check fairness before real use.

## Problems in the legacy work
- `likely_result` / `actual_result` columns were saved into datasets; using them gave 100% accuracy.
- Several splits put the same student in train and test.
- The search behind the hard-coded XGBoost settings is not in the repo, so its test isolation cannot be verified.
- `experiments_improve.py` picked the threshold on the scores it reported.
- Dropping rows with missing values removed about 14% of students, mostly inactive ones,
  before training the saved `.pkl` model.

## Remaining caveats of the extended run
- A score for work submitted by day 28 may not have been marked by day 28.
- Withdrawn students with no recorded unregistration date are kept.
