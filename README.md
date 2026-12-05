# Student academic risk prediction

Predicts, from the first 4 weeks of data, whether a student will Fail or Withdraw (OULAD).

    pip install -r requirements.txt
    python src/train.py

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

## Known limitations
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
