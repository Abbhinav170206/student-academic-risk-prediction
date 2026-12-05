"""Main model: predict at week 8 (day 56) for students still enrolled then."""
import json

import joblib
from sklearn.dummy import DummyClassifier

import features as F
from compare_cutoffs import build
from data import ROOT, folds, load
from train import metrics, search

F.CUTOFF = 56


def main():
    X, y, ids, _ = load()
    total = len(X)
    # Same test students as train.py (train_extended.py splits differently).
    _, test = next(folds().split(X, y, ids))
    test_students = set(ids.iloc[test])
    rows = X[["code_module", "code_presentation"]].astype(str).assign(id_student=ids)
    keep = F.eligible(rows)
    X, y, ids, rows = (o[keep].reset_index(drop=True) for o in (X, y, ids, rows))
    X = build(X, rows)
    te = ids.isin(test_students).to_numpy()
    tr = ~te

    searches = {n: search(n, X[tr], y[tr], ids[tr]) for n in ("xgboost", "hist_gb")}
    best = max(searches, key=lambda n: searches[n].best_score_)
    model = searches[best].best_estimator_
    late = (X["code_presentation"] == "2014J").to_numpy()
    future = search(best, X[~late], y[~late], ids[~late]).best_estimator_
    report = {
        "rows_total": total, "rows_left_by_day_56": total - len(X), "rows_used": len(X),
        "rows_train": int(tr.sum()), "rows_test": int(te.sum()), "students_used": int(ids.nunique()),
        "features": X.shape[1], "selected": best, "cv_accuracy": searches[best].best_score_,
        "baseline_test_accuracy": DummyClassifier().fit(X[tr], y[tr]).score(X[te], y[te]),
        "test": metrics(y[te], model, X[te]),
        "future_cohort_2014J": metrics(y[late], future, X[late]),
    }
    (ROOT / "reports" / "metrics_week8.json").write_text(json.dumps(report, indent=2, default=float))
    joblib.dump(model, ROOT / "models" / "model_week8.joblib")
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
