"""Same protocol as train.py, on students still registered at day 28, with extra features."""
import json

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate

from data import ROOT, folds
from features import load_extended
from train import metrics, pipeline, search, CANDIDATES


def main():
    X, y, ids, outcome, groups, dropped = load_extended()
    train, test = next(folds().split(X, y, ids))
    assert not set(ids.iloc[train]) & set(ids.iloc[test])
    Xtr, ytr, gtr = X.iloc[train], y.iloc[train], ids.iloc[train]
    report = {"dropped_left_by_cutoff": dropped, "rows": len(X), "at_risk_rate": float(y.mean())}
    print(report, flush=True)

    # What each group adds: same fixed model, training data only.
    model = CANDIDATES["hist_gb"][0].set_params(max_iter=400, learning_rate=0.02,
                                                max_leaf_nodes=15, min_samples_leaf=70)
    cols, report["ablation_cv"] = [], {}
    for name, new in groups.items():
        cols = cols + new
        r = cross_validate(pipeline(model), Xtr[cols], ytr, groups=gtr, cv=folds(),
                           scoring=["accuracy", "roc_auc"], n_jobs=-1)
        report["ablation_cv"][name] = {"accuracy": r["test_accuracy"].mean(),
                                       "roc_auc": r["test_roc_auc"].mean()}
        print("+", name, report["ablation_cv"][name], flush=True)

    searches = {n: search(n, Xtr, ytr, gtr) for n in ("logistic", "xgboost", "hist_gb")}
    for n, s in searches.items():
        print(n, "cv_acc", s.best_score_, flush=True)
    best = max(searches, key=lambda n: searches[n].best_score_)
    final = searches[best].best_estimator_
    report.update(selected=best, cv_accuracy=searches[best].best_score_,
                  baseline_test_accuracy=DummyClassifier().fit(Xtr, ytr).score(X.iloc[test], y.iloc[test]),
                  test=metrics(y.iloc[test], final, X.iloc[test]))
    pred = final.predict(X.iloc[test])
    report["share_flagged_by_outcome"] = {k: float(pred[outcome.iloc[test].values == k].mean())
                                          for k in outcome.unique()}

    late = (X["code_presentation"] == "2014J").to_numpy()
    s = search(best, X[~late], y[~late], ids[~late])
    report["future_cohort_2014J"] = metrics(y[late], s.best_estimator_, X[late])

    (ROOT / "reports" / "metrics_extended.json").write_text(json.dumps(report, indent=2, default=float))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models" / "model_extended.joblib")
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
