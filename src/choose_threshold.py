"""Pick the week 8 decision threshold on training data, then score that one on test."""
import json

import joblib
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict

from data import ROOT, folds
from week8 import load_week8

THRESHOLDS = [0.5, 0.45, 0.4, 0.35, 0.3]
# Rule, fixed before looking at results: catch as many at-risk students as possible
# while giving up at most 2 points of accuracy against the best threshold.
MAX_ACCURACY_LOSS = 0.02


def scores(y, p, t):
    pred = p >= t
    return {"accuracy": accuracy_score(y, pred), "at_risk_caught": recall_score(y, pred),
            "precision": precision_score(y, pred), "share_flagged": pred.mean()}


def main():
    X, y, ids, te, _ = load_week8()
    tr = ~te
    model = joblib.load(ROOT / "models" / "model_week8.joblib")  # written by train_week8.py

    p = cross_val_predict(clone(model), X[tr], y[tr], groups=ids[tr], cv=folds(),
                          method="predict_proba", n_jobs=-1)[:, 1]
    table = {t: scores(y[tr], p, t) for t in THRESHOLDS}
    best = max(r["accuracy"] for r in table.values())
    chosen = min(t for t, r in table.items() if r["accuracy"] >= best - MAX_ACCURACY_LOSS)
    for t, r in table.items():
        print(t, {k: round(float(v), 4) for k, v in r.items()})

    test_scores = scores(y[te], model.predict_proba(X[te])[:, 1], chosen)
    report = {"chosen_threshold": chosen, "cv": table, "test_at_chosen": test_scores}
    (ROOT / "reports" / "threshold_week8.json").write_text(json.dumps(report, indent=2, default=float))
    print("chosen", chosen, "test", {k: round(float(v), 4) for k, v in test_scores.items()})


if __name__ == "__main__":
    main()
