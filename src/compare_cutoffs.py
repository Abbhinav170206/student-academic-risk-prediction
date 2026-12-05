"""How much does waiting help? Grouped CV on training students only; the test students are unused."""
import json

import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict

import features as F
from data import CATEGORICAL, ROOT, folds, load
from train import CANDIDATES, pipeline

CUTOFFS = [28, 56, 84]


def build(X, rows):
    """Day-28 columns from the original data plus everything known by F.CUTOFF."""
    parts = [X]
    for table in (F.activity(), F.deadlines(rows), F.history(rows)):
        parts.append(rows.merge(table, on=F.KEY, how="left", validate="1:1").drop(columns=F.KEY))
    out = pd.concat(parts, axis=1)
    cohort = out.groupby([rows["code_module"], rows["code_presentation"]])
    for c in ["total_clicks", "active_days", "mean_score"]:
        out[f"{c}_class_rank"] = cohort[c].rank(pct=True)
    for c in CATEGORICAL:
        out[c] = out[c].astype("category")
    return out


def main():
    X, y, ids, _ = load()
    train, test = next(folds().split(X, y, ids))
    test_students = set(ids.iloc[test])
    rows = X[["code_module", "code_presentation"]].astype(str).assign(id_student=ids)
    is_train = ~ids.isin(test_students).to_numpy()
    F.CUTOFF = max(CUTOFFS)
    still_at_end = F.eligible(rows)
    model = CANDIDATES["hist_gb"][0].set_params(max_iter=400, learning_rate=0.02,
                                                max_leaf_nodes=15, min_samples_leaf=70)
    report = {}
    for cutoff in CUTOFFS:
        F.CUTOFF = cutoff
        for population, keep in [("enrolled_at_cutoff", F.eligible(rows)),
                                 ("same_students_enrolled_day_84", still_at_end)]:
            m = keep & is_train
            sub = rows[m].reset_index(drop=True)
            Xs = build(X[m].reset_index(drop=True), sub)
            ys = y[m].reset_index(drop=True)
            p = cross_val_predict(pipeline(model), Xs, ys, groups=sub["id_student"], cv=folds(),
                                  method="predict_proba", n_jobs=-1)[:, 1]
            r = {"rows": len(ys), "at_risk_rate": ys.mean(),
                 "majority_baseline": max(ys.mean(), 1 - ys.mean()),
                 "accuracy": accuracy_score(ys, p >= 0.5), "roc_auc": roc_auc_score(ys, p),
                 "at_risk_caught": recall_score(ys, p >= 0.5)}
            report[f"day_{cutoff}/{population}"] = r
            print(cutoff, population, {k: round(float(v), 4) for k, v in r.items()}, flush=True)
    (ROOT / "reports" / "metrics_cutoffs.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
