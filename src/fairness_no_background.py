"""Does dropping background features shrink the group gaps? Same folds, threshold 0.4."""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from data import ROOT, folds
from fairness import GROUPS, THRESHOLD
from week8 import load_week8

PAIRS = {"deprivation 0-10% vs 90-100%": ("imd_band", "0-10%", "90-100%"),
         "below A level vs HE": ("highest_education", "Lower Than A Level", "HE Qualification"),
         "disabled vs not": ("disability", "Y", "N"),
         "women vs men": ("gender", "F", "M")}


def main():
    X, y, ids, te, _ = load_week8(background=True)
    X, y, ids = X[~te], y[~te], ids[~te]
    model = joblib.load(ROOT / "models" / "model_week8.joblib")  # written by train_week8.py

    out = []
    for label, features in [("with background", X), ("without background", X.drop(columns=GROUPS))]:
        p = cross_val_predict(clone(model), features, y, groups=ids, cv=folds(),
                              method="predict_proba", n_jobs=-1)[:, 1]
        flag, risk = p >= THRESHOLD, y.to_numpy() == 1
        row = {"model": label, "accuracy": (flag == risk).mean(), "roc_auc": roc_auc_score(y, p),
               "at_risk_caught": flag[risk].mean(), "wrongly_flagged": flag[~risk].mean()}
        for name, (col, a, b) in PAIRS.items():
            ga, gb = (X[col].astype(str) == a).to_numpy(), (X[col].astype(str) == b).to_numpy()
            row[f"{name}: wrongly flagged"] = f"{flag[ga & ~risk].mean():.3f} / {flag[gb & ~risk].mean():.3f}"
            row[f"{name}: caught"] = f"{flag[ga & risk].mean():.3f} / {flag[gb & risk].mean():.3f}"
        out.append(row)
    table = pd.DataFrame(out).set_index("model").T
    table.to_csv(ROOT / "reports" / "fairness_no_background.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
