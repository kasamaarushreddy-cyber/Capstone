"""features.py -- shared feature building for Part B (training) and Part D (copilot re-scoring)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SNAP = pd.Timestamp("2026-03-31")
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKAGE = ["closure_request_logged", "next_cycle_recharge_inr"]


def recharge_features(rech):
    """Per-subscriber n_success_6m, n_failed_6m and recency_days from clean recharges, as of 2026-03-31."""
    r = rech.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= SNAP]
    g = r.groupby("subscriber_id")
    out = pd.DataFrame({
        "n_success_6m": g["status"].apply(lambda s: int((s == "success").sum())),
        "n_failed_6m": g["status"].apply(lambda s: int((s == "failed").sum())),
    })
    last = r[r["status"] == "success"].groupby("subscriber_id")["recharge_date"].max()
    out["recency_days"] = (SNAP - last).dt.days.reindex(out.index)
    return out


def build_features(subs, rech):
    """Join the three recharge features onto subscribers; no recharge rows -> 0 counts, recency stays missing."""
    f = recharge_features(rech)
    df = subs.merge(f, left_on="subscriber_id", right_index=True, how="left")
    df[["n_success_6m", "n_failed_6m"]] = df[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    return df


def make_preprocessor():
    """ColumnTransformer: median+scale numerics; most-frequent+one-hot categoricals."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def to_model_frame(df):
    """Select FEATURES and convert Python None to NaN so the imputers see real missing values."""
    return df[FEATURES].replace({None: np.nan}).astype({c: float for c in NUMERIC})
