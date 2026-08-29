"""
features.py
Feature engineering for the churn model.

All functions operate on the already-cleaned dataframe (see preprocessing.py)
and are pure (no leakage from the target into the features).
"""

import pandas as pd

SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to the cleaned dataframe."""
    df = df.copy()

    # Average monthly spend over the customer's whole lifetime.
    # Guards against divide-by-zero for tenure == 0 customers.
    df["avg_spend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    # Binary flag: new customer (first 6 months, the highest-risk window)
    df["new_customer"] = (df["tenure"] < 6).astype(int)

    # Binary flag: paying more than the 75th-percentile-ish threshold
    df["high_monthly_charge"] = (df["MonthlyCharges"] > 80).astype(int)

    # Count of optional add-on services actually subscribed to.
    # More add-ons = more "sticky" / invested customer.
    present_cols = [c for c in SERVICE_COLUMNS if c in df.columns]
    df["num_services"] = (df[present_cols] == "Yes").sum(axis=1)

    # Tenure-to-charge ratio: how much "history" per dollar of monthly bill.
    # Low values mean a new customer paying a lot -> high risk profile.
    df["tenure_per_dollar"] = df["tenure"] / df["MonthlyCharges"].replace(0, 1)

    return df


FEATURES_ADDED = [
    "avg_spend",
    "new_customer",
    "high_monthly_charge",
    "num_services",
    "tenure_per_dollar",
]
