"""Extra features from the raw OULAD tables. Nothing dated after CUTOFF is used."""
import numpy as np
import pandas as pd

from data import CATEGORICAL, ROOT, load

CSV = ROOT / "data" / "oulad" / "csv"
CUTOFF = 28
KEY = ["code_module", "code_presentation", "id_student"]


def read(name, **kw):
    return pd.read_csv(CSV / f"{name}.csv", na_values="?", **kw)


def eligible(rows):
    """Students still registered at the cutoff. Others have an outcome already known."""
    reg = rows[KEY].merge(read("studentRegistration"), on=KEY, how="left", validate="1:1")
    left = reg["date_unregistration"]
    return (left.isna() | (left > CUTOFF)).to_numpy()


def activity():
    v = pd.concat(c[c["date"] <= CUTOFF] for c in read("studentVle", chunksize=1_000_000))
    daily = v.groupby(KEY + ["date"], as_index=False)["sum_click"].sum()
    during = daily[daily["date"] >= 0]
    g = during.groupby(KEY)
    out = pd.DataFrame({"days_since_active": CUTOFF - g["date"].max(),
                        "total_clicks": g["sum_click"].sum(), "active_days": g.size()})
    weeks = CUTOFF // 7
    for w in range(weeks):
        lo, hi = w * 7, (w + 1) * 7 + (1 if w == weeks - 1 else 0)  # last week includes CUTOFF
        part = during[(during["date"] >= lo) & (during["date"] < hi)]
        out[f"clicks_w{w + 1}"] = part.groupby(KEY)["sum_click"].sum()
    # Longest run of days without a click, counting both ends of the window.
    gap = g["date"].agg(lambda d: np.diff(np.r_[-1, np.sort(d.to_numpy()), CUTOFF + 1]).max() - 1)
    out["longest_gap"] = gap
    pre = daily[daily["date"] < 0].groupby(KEY)
    out = out.join(pd.DataFrame({"pre_clicks": pre["sum_click"].sum(),
                                 "pre_active_days": pre.size()}), how="outer")
    zero = [c for c in out if c.startswith(("clicks_w", "pre_"))]
    out[zero] = out[zero].fillna(0)
    out["click_trend"] = out[f"clicks_w{weeks}"] - out["clicks_w1"]
    return out.reset_index()


def deadlines(rows):
    a = read("assessments")
    due = a[a["date"] <= CUTOFF]
    sub = read("studentAssessment")
    sub = sub[(sub["date_submitted"] <= CUTOFF) & (sub["is_banked"] == 0)]
    sub = sub.merge(due, on="id_assessment").drop_duplicates(["id_assessment", "id_student"])
    sub["days_early"] = sub["date"] - sub["date_submitted"]
    g = sub.groupby(KEY)
    done = pd.DataFrame({"due_submitted": g.size(), "mean_days_early": g["days_early"].mean(),
                         "min_days_early": g["days_early"].min(),
                         "late_count": g["days_early"].agg(lambda s: (s < 0).sum()),
                         "min_score": g["score"].min(), "mean_score": g["score"].mean()}).reset_index()
    n_due = due.groupby(KEY[:2]).size().rename("n_due").reset_index()
    out = rows[KEY].merge(n_due, on=KEY[:2], how="left").merge(done, on=KEY, how="left")
    out["n_due"] = out["n_due"].fillna(0)
    out[["due_submitted", "late_count"]] = out[["due_submitted", "late_count"]].fillna(0)
    out["missed_deadlines"] = out["n_due"] - out["due_submitted"]
    return out


def history(rows):
    """Earlier courses that had finished. Presentations at least two terms back only,
    because adjacent ones can still be running (courses last about 8-9 months)."""
    term = {"2013B": 0, "2013J": 1, "2014B": 2, "2014J": 3}
    info = read("studentInfo")[KEY + ["final_result"]]
    pairs = rows[KEY].merge(info, on="id_student", suffixes=("", "_old"))
    pairs = pairs[pairs["code_presentation"].map(term) - pairs["code_presentation_old"].map(term) >= 2]
    pairs["passed"] = pairs["final_result"].isin(["Pass", "Distinction"])
    g = pairs.groupby(KEY)["passed"]
    done = pd.DataFrame({"prior_courses": g.size(), "prior_passed": g.sum()}).reset_index()
    return rows[KEY].merge(done, on=KEY, how="left").fillna({"prior_courses": 0, "prior_passed": 0})


def load_extended():
    X, y, ids, outcome = load()
    rows = X[["code_module", "code_presentation"]].astype(str).assign(id_student=ids)
    keep = eligible(rows)
    X, y, ids, outcome, rows = (o[keep].reset_index(drop=True) for o in (X, y, ids, outcome, rows))
    base = list(X.columns)
    groups = {"original": base}

    def add(name, table):
        nonlocal X
        new = rows.merge(table, on=KEY, how="left", validate="1:1").drop(columns=KEY)
        X = pd.concat([X, new], axis=1)
        groups[name] = list(new.columns)

    add("activity", activity())
    add("deadlines", deadlines(rows))
    # Rank within the class. Uses classmates' features at day 28, never their outcomes.
    cohort = X.groupby([rows["code_module"], rows["code_presentation"]])
    ranked = ["vle_clicks_week1_4", "vle_active_days_week1_4", "vle_unique_sites_week1_4",
              "early_assessment_score_mean_by_day28", "pre_clicks", "clicks_w4"]
    ranks = pd.DataFrame({f"{c}_class_rank": cohort[c].rank(pct=True) for c in ranked})
    X = pd.concat([X, ranks], axis=1)
    groups["class_rank"] = list(ranks.columns)
    add("history", history(rows))
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X, y, ids, outcome, groups, int((~keep).sum())
