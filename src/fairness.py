"""Week 8 error rates by group at threshold 0.4, from cross-validation on training students."""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

from data import ROOT, folds
from week8 import load_week8

THRESHOLD = 0.4
GROUPS = ["gender", "disability", "age_band", "highest_education", "imd_band", "region"]


def main():
    X, y, ids, te, groups = load_week8()
    tr = ~te
    model = joblib.load(ROOT / "models" / "model_week8.joblib")  # written by train_week8.py
    p = cross_val_predict(clone(model), X[tr], y[tr], groups=ids[tr], cv=folds(),
                          method="predict_proba", n_jobs=-1)[:, 1]
    d = groups[tr].assign(actual=y[tr].to_numpy(), flag=(p >= THRESHOLD).astype(int))
    out = []
    for col in GROUPS:
        for name, g in d.groupby(col):
            out.append({"attribute": col, "group": name, "students": len(g),
                        "actually_at_risk": g.actual.mean(),
                        "at_risk_caught": g.flag[g.actual == 1].mean(),
                        "wrongly_flagged": g.flag[g.actual == 0].mean(),
                        "flags_correct": g.actual[g.flag == 1].mean(),
                        "accuracy": (g.flag == g.actual).mean()})
    out = pd.DataFrame(out).round(3)
    out.to_csv(ROOT / "reports" / "fairness_week8.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
