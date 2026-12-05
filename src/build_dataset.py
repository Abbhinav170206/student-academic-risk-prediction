"""Rebuild every input column from the raw OULAD tables, for any prediction day.

The rules were recovered by comparing with the supplied file at day 28; its own
builder is not in the repository. `python src/build_dataset.py` checks the match.
"""
import numpy as np
import pandas as pd

from data import RAW, ROOT
from features import KEY, read


def build_base(cutoff=28):
    out = read("studentInfo")
    out["imd_band"] = out["imd_band"].fillna("?")
    out = out.merge(read("courses"), on=KEY[:2], how="left")
    reg = read("studentRegistration")[KEY + ["date_registration"]]
    out = out.merge(reg, on=KEY, how="left", validate="1:1")
    out["registration_days_before_start"] = -out.pop("date_registration")

    v = pd.concat(c[c["date"].between(0, cutoff)] for c in read("studentVle", chunksize=1_000_000))
    g = v.groupby(KEY)
    act = pd.DataFrame({"vle_clicks_week1_4": g["sum_click"].sum(),
                        "vle_active_days_week1_4": g["date"].nunique(),
                        "vle_unique_sites_week1_4": g["id_site"].nunique(),
                        "vle_avg_clicks_per_active_day": g["sum_click"].mean()})  # really: per log row
    sites = read("vle")[["id_site", "activity_type"]]
    kinds = (v.merge(sites, on="id_site", how="left")
             .pivot_table(index=KEY, columns="activity_type", values="sum_click", aggfunc="sum"))
    act = act.join(kinds.add_prefix("clicks_type_")).reset_index()
    out = out.merge(act, on=KEY, how="left")

    a = read("studentAssessment").merge(read("assessments"), on="id_assessment")
    a = a[a["date_submitted"].between(0, cutoff) & (a["date"] <= cutoff) & a["score"].notna()]
    a = a.assign(product=a["score"] * a["weight"])
    g = a.groupby(KEY)
    marks = pd.DataFrame({
        "early_assessment_count_by_day28": g.size(),
        "early_assessment_score_mean_by_day28": g["score"].mean(),
        # Weighted by assessment weight; plain mean when all submitted work weighs zero.
        "early_assessment_weighted_score_by_day28":
            (g["product"].sum() / g["weight"].sum().replace(0, np.nan)).fillna(g["score"].mean()),
        "early_assessment_avg_submission_day": g["date_submitted"].mean()}).reset_index()
    out = out.merge(marks, on=KEY, how="left")

    # Same columns and order as the supplied file. Names keep "week1_4"/"day28" at any cutoff.
    columns = pd.read_csv(RAW, nrows=0).columns
    out = out.reindex(columns=columns)
    zero = [c for c in columns if c.startswith(("vle_", "clicks_type_", "early_"))]
    out[zero] = out[zero].fillna(0)
    return out


def verify():
    """Share of rows where each rebuilt day-28 column equals the supplied one."""
    old, new = pd.read_csv(RAW), build_base(28)
    both = old.merge(new, on=KEY, suffixes=("", "_new"), validate="1:1")
    assert len(both) == len(old) == len(new)
    match = {}
    for c in old.columns.drop(KEY):
        a, b = both[c], both[f"{c}_new"]
        if pd.api.types.is_numeric_dtype(a):
            match[c] = np.isclose(a, b, equal_nan=True).mean()
        else:
            match[c] = ((a == b) | (a.isna() & b.isna())).mean()
    return pd.Series(match)


if __name__ == "__main__":
    m = verify()
    print(f"{(m == 1).sum()} of {len(m)} columns match exactly")
    print(m[m < 1].to_string())
    out = ROOT / "data" / "processed" / "dataset_day28.csv"
    out.parent.mkdir(exist_ok=True)
    build_base(28).to_csv(out, index=False)
    print("Saved", out)
