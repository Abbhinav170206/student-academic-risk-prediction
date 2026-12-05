"""Overfitting check for the week 8 model, plus simpler variants compared by CV."""
import json

import joblib
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import cross_validate

import features as F
from compare_cutoffs import build
from data import ROOT, folds, load

F.CUTOFF = 56


def main():
    X, y, ids, _ = load()
    _, test = next(folds().split(X, y, ids))
    test_students = set(ids.iloc[test])
    rows = X[["code_module", "code_presentation"]].astype(str).assign(id_student=ids)
    keep = F.eligible(rows)
    X, y, ids, rows = (o[keep].reset_index(drop=True) for o in (X, y, ids, rows))
    X = build(X, rows)
    te = ids.isin(test_students).to_numpy()
    tr = ~te
    saved = joblib.load(ROOT / "models" / "model_week8.joblib")  # written by train_week8.py
    variants = {
        "current": {},
        "depth_3": {"model__max_depth": 3},
        "depth_2": {"model__max_depth": 2},
        "strong_regularisation": {"model__max_depth": 3, "model__min_child_weight": 20,
                                  "model__reg_lambda": 20},
    }
    report = {"current_params": {k: saved.named_steps["model"].get_params()[k] for k in
                                 ("n_estimators", "max_depth", "learning_rate", "min_child_weight", "reg_lambda")}}
    for name, params in variants.items():
        m = clone(saved).set_params(**params)
        r = cross_validate(m, X[tr], y[tr], groups=ids[tr], cv=folds(), scoring=["accuracy", "roc_auc"],
                           return_train_score=True, n_jobs=-1)
        report[name] = {"train_accuracy": r["train_accuracy"].mean(), "cv_accuracy": r["test_accuracy"].mean(),
                        "cv_std": r["test_accuracy"].std(), "train_auc": r["train_roc_auc"].mean(),
                        "cv_auc": r["test_roc_auc"].mean()}
        print(name, {k: round(float(v), 4) for k, v in report[name].items()}, flush=True)
    for label, mask in [("train", tr), ("test", te)]:
        p = saved.predict_proba(X[mask])[:, 1]
        report[f"saved_model_{label}"] = {"accuracy": accuracy_score(y[mask], p >= 0.5),
                                          "roc_auc": roc_auc_score(y[mask], p)}
    (ROOT / "reports" / "overfitting_week8.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: report[k] for k in ("current_params", "saved_model_train", "saved_model_test")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
