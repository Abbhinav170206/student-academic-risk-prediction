"""Quick experiments: does anything beyond the tuned XGBoost raise accuracy?"""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
warnings.filterwarnings("ignore")

df = pd.read_csv("student_performance_feature_engineered.csv").replace([np.inf, -np.inf], np.nan)
y = df["academic_risk"]

def prep(d):
    X = d.drop(columns=["final_result", "academic_risk", "id_student"])
    cat = X.select_dtypes(include=["object", "string"]).columns
    X[cat] = X[cat].astype("category")
    return X

xgb = lambda: XGBClassifier(n_estimators=1128, learning_rate=0.0168, max_depth=6, min_child_weight=9,
                            subsample=0.935, colsample_bytree=0.41, gamma=2.56, reg_alpha=0.0296,
                            reg_lambda=1.55, max_cat_to_onehot=7, enable_categorical=True,
                            tree_method="hist", random_state=42, n_jobs=-1)
lgb = lambda: LGBMClassifier(n_estimators=1175, learning_rate=0.0111, num_leaves=22, min_child_samples=69,
                             subsample=0.68, subsample_freq=1, colsample_bytree=0.64, reg_alpha=0.0486,
                             reg_lambda=6.41, random_state=42, n_jobs=-1, verbose=-1)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

def report(name, model, X):
    p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    best_t = max(np.arange(0.3, 0.71, 0.01), key=lambda t: accuracy_score(y, p >= t))
    print(f"{name:40s} acc={accuracy_score(y, p >= 0.5):.4f} auc={roc_auc_score(y, p):.4f} "
          f"(acc at best threshold {best_t:.2f}: {accuracy_score(y, p >= best_t):.4f})", flush=True)

X = prep(df)
report("1. Tuned XGBoost (baseline)", xgb(), X)

# 2. Cohort-relative features: how a student compares with their own module/presentation
d2 = df.copy()
grp = d2.groupby(["code_module", "code_presentation"])
for c in ["vle_clicks_week1_4", "vle_active_days_week1_4", "early_score_percentage",
          "early_assessment_count_by_day28", "vle_unique_sites_week1_4"]:
    d2[f"{c}_vs_cohort"] = (d2[c] - grp[c].transform("mean")) / (grp[c].transform("std") + 1e-9)
    d2[f"{c}_cohort_rank"] = grp[c].rank(pct=True)
X2 = prep(d2)
report("2. + cohort-relative features", xgb(), X2)

# 3. Stacking XGBoost + LightGBM
stack = StackingClassifier([("xgb", xgb()), ("lgb", lgb())],
                           final_estimator=LogisticRegression(), cv=5, n_jobs=1)
report("3. Stack XGB + LGBM + cohort features", stack, X2)

# 4. Different task: Pass vs Fail only (Withdrawn removed)
mask = df["final_result"] != "Withdrawn"
y_saved = y
y = y_saved[mask].reset_index(drop=True)
report("4. Pass vs Fail only (no Withdrawn)", xgb(), X2[mask].reset_index(drop=True))
