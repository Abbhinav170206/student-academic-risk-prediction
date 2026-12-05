"""Loading, features and splits. Everything here is row-wise: nothing is learned from data."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "OULAD_Early_Academic_Performance_Dataset.csv"
SEED = 42
CATEGORICAL = ["code_module", "code_presentation", "gender", "region",
               "highest_education", "imd_band", "age_band", "disability"]
# Never features: the id and the outcome itself.
NOT_FEATURES = ["id_student", "final_result"]


def add_features(df):
    """Uses only information in the same row, available by day 28."""
    df = df.copy()
    clicks = df["vle_clicks_week1_4"]
    days = df["vle_active_days_week1_4"]
    sites = df["vle_unique_sites_week1_4"]
    df["clicks_per_unique_site"] = clicks / sites.replace(0, np.nan)
    df["activity_consistency"] = days / 28
    df["no_activity"] = (clicks.fillna(0) == 0).astype(int)
    df["no_early_assessment"] = (df["early_assessment_count_by_day28"].fillna(0) == 0).astype(int)
    return df


def load():
    df = add_features(pd.read_csv(RAW))
    y = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)  # 1 = at risk
    X = df.drop(columns=NOT_FEATURES)
    for c in CATEGORICAL:
        # Fixes the category list only; no statistic or label is involved.
        X[c] = X[c].astype("category")
    return X, y, df["id_student"], df["final_result"]


def folds(n_splits=5):
    """A student who took several modules always stays on one side of a split."""
    return StratifiedGroupKFold(n_splits, shuffle=True, random_state=SEED)
