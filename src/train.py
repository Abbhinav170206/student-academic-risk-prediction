"""Select a model with grouped CV on the training data, then score the test set once."""
import json

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data import ROOT, SEED, folds, load


def pipeline(model):
    # Imputer, scaler and encoder are inside the pipeline, so each CV fold fits its own.
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         selector(dtype_include="category")),
    ])
    return Pipeline([("pre", pre), ("model", model)])


CANDIDATES = {
    "logistic": (LogisticRegression(max_iter=3000), {"C": [0.01, 0.1, 1, 10]}),
    "random_forest": (RandomForestClassifier(n_estimators=300, random_state=SEED), {
        "min_samples_leaf": [2, 5, 10, 20], "max_features": ["sqrt", 0.3], "max_depth": [10, 16, None]}),
    "xgboost": (XGBClassifier(random_state=SEED, n_jobs=1, subsample=0.8), {
        "n_estimators": [300, 600, 1000], "learning_rate": [0.01, 0.02, 0.05], "max_depth": [3, 4, 6],
        "min_child_weight": [1, 5, 10], "colsample_bytree": [0.4, 0.7], "reg_lambda": [1, 5, 10]}),
    "hist_gb": (HistGradientBoostingClassifier(random_state=SEED, early_stopping=False), {
        "max_iter": [200, 400, 800], "learning_rate": [0.01, 0.02, 0.05], "max_leaf_nodes": [15, 31],
        "min_samples_leaf": [20, 70, 150], "l2_regularization": [1, 5, 10]}),
}


def search(name, X, y, groups):
    model, grid = CANDIDATES[name]
    s = RandomizedSearchCV(pipeline(model), {f"model__{k}": v for k, v in grid.items()},
                           n_iter=min(20, int(np.prod([len(v) for v in grid.values()]))),
                           scoring=["accuracy", "roc_auc"], refit="accuracy", cv=folds(),
                           random_state=SEED, n_jobs=-1, return_train_score=True)
    return s.fit(X, y, groups=groups)


def metrics(y, model, X):
    p = model.predict_proba(X)[:, 1]
    pred = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, p),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred)}


def main():
    X, y, groups, outcome = load()
    train, test = next(folds().split(X, y, groups))  # one fold = ~20% held out
    assert not set(groups.iloc[train]) & set(groups.iloc[test])
    Xtr, ytr, gtr = X.iloc[train], y.iloc[train], groups.iloc[train]
    Xte, yte = X.iloc[test], y.iloc[test]

    searches, cv = {}, {}
    for name in CANDIDATES:
        s = searches[name] = search(name, Xtr, ytr, gtr)
        i, r = s.best_index_, s.cv_results_
        cv[name] = {"cv_accuracy": r["mean_test_accuracy"][i], "cv_std": r["std_test_accuracy"][i],
                    "cv_roc_auc": r["mean_test_roc_auc"][i],
                    "overfit_gap": r["mean_train_accuracy"][i] - r["mean_test_accuracy"][i],
                    "params": s.best_params_}
        print(f"{name:14s} cv_acc={cv[name]['cv_accuracy']:.4f} +/-{cv[name]['cv_std']:.4f} "
              f"auc={cv[name]['cv_roc_auc']:.4f} train-cv gap={cv[name]['overfit_gap']:.4f}", flush=True)

    # Chosen on CV only. The test set plays no part in this.
    best = max(cv, key=lambda n: cv[n]["cv_accuracy"])
    model = searches[best].best_estimator_

    pred = model.predict(Xte)
    report = {
        "selected": best, "cv": cv,
        "baseline_test_accuracy": DummyClassifier().fit(Xtr, ytr).score(Xte, yte),
        "test": metrics(yte, model, Xte),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
        "share_flagged_at_risk_by_outcome": {
            k: float(pred[outcome.iloc[test].values == k].mean()) for k in outcome.unique()},
    }

    # Realistic check: learn from earlier cohorts, predict the latest one.
    late = (X["code_presentation"] == "2014J").to_numpy()
    s = search(best, X[~late], y[~late], groups[~late])
    report["future_cohort_2014J"] = metrics(y[late], s.best_estimator_, X[late])

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    joblib.dump(model, ROOT / "models" / "model.joblib")
    print(json.dumps({k: v for k, v in report.items() if k != "cv"}, indent=2, default=float))


if __name__ == "__main__":
    main()
