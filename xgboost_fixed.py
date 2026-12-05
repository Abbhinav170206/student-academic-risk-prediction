import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)

# 1. Load dataset
df = pd.read_csv(r"D:\student perf pred\student_performance_with_results.csv")

# 2. Separate features and target
# Drop the id, the target, and every column derived from the outcome:
#   final_result  -> raw outcome (academic_risk is built from it)
#   actual_result -> exact text copy of academic_risk ("Pass"/"Fail")
#   likely_result -> predictions from a model trained on these same labels
leakage_cols = ["id_student", "final_result", "academic_risk",
                "actual_result", "likely_result"]
X = df.drop(columns=leakage_cols, errors="ignore")

y = df["academic_risk"].astype(int)

# 3. Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# 4. Identify categorical and numerical columns
categorical_cols = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

numerical_cols = X.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# 7. Build XGBoost pipeline (tuned hyperparameters)
xgb_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", xgb.XGBClassifier(
        n_estimators=1128,
        learning_rate=0.0168,
        max_depth=6,
        min_child_weight=9,
        subsample=0.935,
        colsample_bytree=0.41,
        gamma=2.56,
        reg_alpha=0.0296,
        reg_lambda=1.55,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    ))
])

# 8. Train
xgb_model.fit(X_train, y_train)

# 9. Predictions
y_pred = xgb_model.predict(X_test)
y_prob = xgb_model.predict_proba(X_test)[:, 1]

# 10. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

# 11. Sanity check: a leaked column would dominate feature importance
feature_names = xgb_model.named_steps["preprocessor"].get_feature_names_out()
importances = pd.Series(
    xgb_model.named_steps["classifier"].feature_importances_,
    index=feature_names
).sort_values(ascending=False)
print("Top 10 features:\n")
print(importances.head(10).round(4).to_string())
