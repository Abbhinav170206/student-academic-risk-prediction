"""SHAP importance for the saved model, and the effect of class weighting (training data only)."""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict

from data import CATEGORICAL, ROOT, folds
from features import load_extended


def main():
    X, y, ids, _, _, _ = load_extended()
    train, _ = next(folds().split(X, y, ids))
    X, y, ids = X.iloc[train], y.iloc[train], ids.iloc[train]
    model = joblib.load(ROOT / "models" / "model_extended.joblib")  # written by train_extended.py

    pre, booster = model.named_steps["pre"], model.named_steps["model"].get_booster()
    # XGBoost computes exact tree SHAP values itself; the last column is the base value.
    values = booster.predict(xgb.DMatrix(pre.transform(X)), pred_contribs=True)[:, :-1]
    names = []
    for n in pre.get_feature_names_out():
        n = n.split("__", 1)[1].removeprefix("missingindicator_")
        names.append(next((c for c in CATEGORICAL if n.startswith(c + "_")), n))
    # Add one-hot and missing-indicator columns back into their source feature first.
    per_feature = pd.DataFrame(values, columns=names).T.groupby(level=0).sum().T
    importance = per_feature.abs().mean().sort_values(ascending=False)
    importance.rename("mean_abs_shap").to_csv(ROOT / "reports" / "shap_importance.csv")
    print(importance.head(12).round(3).to_string())

    print("\nat-risk share:", round(y.mean(), 3))
    weighted = clone(model).set_params(model__scale_pos_weight=(y == 0).sum() / (y == 1).sum())
    for label, m in [("unweighted", model), ("weighted", weighted)]:
        p = cross_val_predict(m, X, y, groups=ids, cv=folds(), method="predict_proba", n_jobs=-1)[:, 1]
        for t in (0.5, 0.4, 0.3):
            pred = p >= t
            print(f"{label:10s} threshold={t} accuracy={accuracy_score(y, pred):.3f} "
                  f"caught={recall_score(y, pred):.3f} precision={precision_score(y, pred):.3f}")


if __name__ == "__main__":
    main()
