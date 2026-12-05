"""Main model: predict at week 8 (day 56) for students still enrolled then, without background."""
import json

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from xgboost import XGBClassifier

from data import ROOT, folds
from train import metrics, pipeline
from week8 import load_week8

# Depth 3 chosen by cross-validation (check_overfit.py): far smaller train-validation gap
# than the depth 6 search winner, for about the same validation accuracy.
PARAMS = dict(n_estimators=600, max_depth=3, learning_rate=0.02, min_child_weight=5,
              reg_lambda=5, colsample_bytree=0.7, subsample=0.8, random_state=42, n_jobs=1)


def main():
    X, y, ids, te, _ = load_week8()
    total = X.attrs["rows_total"]
    tr = ~te

    model = pipeline(XGBClassifier(**PARAMS))
    cv = cross_validate(model, X[tr], y[tr], groups=ids[tr], cv=folds(), return_train_score=True, n_jobs=-1)
    model.fit(X[tr], y[tr])
    late = (X["code_presentation"] == "2014J").to_numpy()
    future = pipeline(XGBClassifier(**PARAMS)).fit(X[~late], y[~late])
    report = {
        "rows_total": total, "rows_left_by_day_56": total - len(X), "rows_used": len(X),
        "rows_train": int(tr.sum()), "rows_test": int(te.sum()), "students_used": int(ids.nunique()),
        "features": X.shape[1], "params": PARAMS, "cv_accuracy": cv["test_score"].mean(),
        "cv_train_accuracy": cv["train_score"].mean(),
        "train_accuracy": model.score(X[tr], y[tr]),
        "baseline_test_accuracy": DummyClassifier().fit(X[tr], y[tr]).score(X[te], y[te]),
        "test": metrics(y[te], model, X[te]),
        "future_cohort_2014J": metrics(y[late], future, X[late]),
    }
    (ROOT / "reports" / "metrics_week8.json").write_text(json.dumps(report, indent=2, default=float))
    joblib.dump(model, ROOT / "models" / "model_week8.joblib")
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
