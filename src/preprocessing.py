"""
preprocessing.py
Cleaning utilities for the IBM Telco Customer Churn dataset.
"""

import pandas as pd


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw Telco churn CSV."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Telco churn dataframe:
      - Coerce TotalCharges to numeric (it's stored as string in the raw file
        and has 11 blank values for customers with tenure == 0, i.e. brand new
        sign-ups who haven't been billed yet).
      - Fill those with 0 rather than dropping, since tenure == 0 with no
        charges is a legitimate state, not corrupted data.
      - Drop the customerID identifier column (not predictive).
      - Map the Churn target to binary 1/0.
      - Strip whitespace from object columns.
    """
    df = df.copy()

    # TotalCharges arrives as an object dtype because of blank strings
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    still_null = df["TotalCharges"].isnull()
    # These are all tenure == 0 customers in this dataset; confirm and fill.
    df.loc[still_null, "TotalCharges"] = 0

    # Strip whitespace on all string columns
    obj_cols = df.select_dtypes(include="object").columns
    for c in obj_cols:
        df[c] = df[c].astype(str).str.strip()

    # Drop identifier
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Encode target (robust to pandas' object vs. string dtype variants)
    if not pd.api.types.is_numeric_dtype(df["Churn"]):
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    return df


def get_customer_ids(path: str) -> pd.Series:
    """Return the customerID column separately, for joining predictions back."""
    df = pd.read_csv(path)
    return df["customerID"]
