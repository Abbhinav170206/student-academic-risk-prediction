"""The week 8 data, shared by every week 8 script so they all use the same features and split."""
import features as F
from compare_cutoffs import build
from data import folds, load

F.CUTOFF = 56
# Not model inputs: removing them narrowed group error gaps (fairness_no_background.py).
BACKGROUND = ["gender", "region", "highest_education", "imd_band", "age_band", "disability"]


def load_week8(background=False):
    """Returns X, y, student ids, test-row mask and the background columns (for auditing)."""
    X, y, ids, _ = load()
    total = len(X)
    # Same test students as train.py (train_extended.py splits differently).
    _, test = next(folds().split(X, y, ids))
    test_students = set(ids.iloc[test])
    rows = X[["code_module", "code_presentation"]].astype(str).assign(id_student=ids)
    keep = F.eligible(rows)
    X, y, ids, rows = (o[keep].reset_index(drop=True) for o in (X, y, ids, rows))
    X = build(X, rows)
    X.attrs["rows_total"] = total
    groups = X[BACKGROUND].astype(str)
    if not background:
        X = X.drop(columns=BACKGROUND)
    return X, y, ids, ids.isin(test_students).to_numpy(), groups
