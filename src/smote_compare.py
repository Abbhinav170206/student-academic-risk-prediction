"""SMOTE against simpler balancing. SMOTE sees only the training part of each fold."""
import joblib
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import ROOT, SEED, folds
from features import load_extended


def main():
    X, y, ids, _, _, _ = load_extended()
    train, _ = next(folds().split(X, y, ids))
    X, y, ids = X.iloc[train], y.iloc[train], ids.iloc[train]
    plain = joblib.load(ROOT / "models" / "model_extended.joblib")  # written by train_extended.py
    model = plain.named_steps["model"]

    # imblearn's Pipeline resamples during fit only, never when predicting.
    impute = ColumnTransformer(
        [("num", SimpleImputer(strategy="median", add_indicator=True), selector(dtype_include="number"))],
        remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
    encode = ColumnTransformer([
        ("num", StandardScaler(), selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         selector(dtype_include="category"))])
    smote = Pipeline([("impute", impute),
                      ("smote", SMOTENC(categorical_features="auto", random_state=SEED)),
                      ("encode", encode), ("model", clone(model))])
    weighted = clone(plain).set_params(model__scale_pos_weight=(y == 0).sum() / (y == 1).sum())

    runs = {}
    for name, m in [("none", plain), ("class weight", weighted), ("SMOTE", smote)]:
        runs[name] = cross_val_predict(m, X, y, groups=ids, cv=folds(),
                                       method="predict_proba", n_jobs=-1)[:, 1]
    rows = [(n, 0.5, p) for n, p in runs.items()] + [("none", 0.4, runs["none"])]
    lines = ["method,threshold,accuracy,at_risk_caught,precision,roc_auc"]
    for name, t, p in rows:
        pred = p >= t
        lines.append(f"{name},{t},{accuracy_score(y, pred):.4f},{recall_score(y, pred):.4f},"
                     f"{precision_score(y, pred):.4f},{roc_auc_score(y, p):.4f}")
    (ROOT / "reports" / "smote_comparison.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
