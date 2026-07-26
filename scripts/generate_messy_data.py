"""
generate_messy_data.py

Takes the clean IBM Telco Customer Churn CSV and deliberately messes it up
in documented, reproducible ways, simulating real production data:

  1. Missing values injected non-randomly (correlated with churn, not pure random)
  2. Inconsistent categorical labels (Yes/yes/Y/1 all meaning the same thing)
  3. Duplicate customer rows (simulates duplicate CRM ingestion)
  4. Impossible values (negative tenure, currency-symbol strings)
  5. Split into 3 separate CSVs that must be joined on customerID
     (mimics a real warehouse where churn signal is scattered across tables)

Run:
    python scripts/generate_messy_data.py
"""

import pandas as pd
import numpy as np

RANDOM_SEED = 42
RAW_PATH = "data/data.csv"   # <-- your downloaded Kaggle CSV
OUT_DIR = "data/raw"

np.random.seed(RANDOM_SEED)


def inject_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Make missingness non-random: correlated with churn / tenure,
    because that's how real missingness usually behaves (it's a trap
    if you just drop rows with .dropna() later)."""
    df = df.copy()

    # TotalCharges: new customers (low tenure) are more likely to have
    # a blank TotalCharges field (billing hasn't kicked in yet) -- mirrors
    # a real quirk in this exact dataset.
    low_tenure_mask = df["tenure"] < 3
    drop_idx = df[low_tenure_mask].sample(frac=0.4, random_state=RANDOM_SEED).index
    df.loc[drop_idx, "TotalCharges"] = np.nan

    # PaymentMethod: missing more often for churned customers
    # (proxy for "broken signup" segment)
    churned_idx = df[df["Churn"] == "Yes"].sample(frac=0.15, random_state=RANDOM_SEED).index
    df.loc[churned_idx, "PaymentMethod"] = np.nan

    # tenure: a small chunk missing completely at random (simulates a
    # sensor/ETL glitch, not a business pattern)
    random_idx = df.sample(frac=0.03, random_state=RANDOM_SEED).index
    df.loc[random_idx, "tenure"] = np.nan

    return df


def mess_up_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Make Yes/No columns inconsistent, like different systems writing
    different conventions into the same field."""
    df = df.copy()
    variants = {"Yes": ["Yes", "yes", "Y", "1"], "No": ["No", "no", "N", "0"]}

    for col in ["Partner", "Dependents", "PaperlessBilling", "PhoneService",
                "OnlineSecurity", "TechSupport", "StreamingTV"]:
        def randomize(val):
            if val in variants:
                return np.random.choice(variants[val])
            return val
        mask = df.sample(frac=0.3, random_state=RANDOM_SEED).index
        df.loc[mask, col] = df.loc[mask, col].apply(randomize)

    return df


def inject_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Duplicate a handful of customers with slightly different timestamps,
    like a CRM re-syncing the same record twice."""
    dupes = df.sample(frac=0.05, random_state=RANDOM_SEED).copy()
    dupes["_ingested_at"] = "2026-07-26"
    df = df.copy()
    df["_ingested_at"] = "2026-07-26"
    return pd.concat([df, dupes], ignore_index=True)


def inject_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """A few rows with values that should be impossible, forcing you to
    write real validation logic instead of trusting the data blindly."""
    df = df.copy()
    idx = df.sample(n=min(5, len(df)), random_state=RANDOM_SEED).index
    df.loc[idx, "tenure"] = -1  # negative tenure

    idx2 = df.sample(n=min(5, len(df)), random_state=RANDOM_SEED + 1).index
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(object)  # allow mixed types in this column
    df.loc[idx2, "MonthlyCharges"] = df.loc[idx2, "MonthlyCharges"].astype(str) + "$"

    return df


def split_into_tables(df: pd.DataFrame):
    """Split one table into three, joined on customerID, mimicking a real
    warehouse where churn signal is scattered across tables. This directly
    reuses the medallion warehouse skillset.

    - demographics: who the customer is
    - subscription: what services/contract they have
    - billing: money + tenure + the churn label itself
    """
    demographics_cols = ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents"]

    subscription_cols = [
        "customerID", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    ]

    billing_cols = ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn", "_ingested_at"]

    demographics = df[demographics_cols].copy()
    subscription = df[subscription_cols].copy()
    billing = df[billing_cols].copy()
    return demographics, subscription, billing


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded clean data: {df.shape}")

    df = inject_missing_values(df)
    df = mess_up_categoricals(df)
    df = inject_impossible_values(df)
    df = inject_duplicates(df)

    print(f"After messing up: {df.shape}")
    print("Missing values per column:\n", df.isna().sum()[df.isna().sum() > 0])

    demographics, subscription, billing = split_into_tables(df)

    demographics.to_csv(f"{OUT_DIR}/customer_demographics.csv", index=False)
    subscription.to_csv(f"{OUT_DIR}/customer_subscription.csv", index=False)
    billing.to_csv(f"{OUT_DIR}/customer_billing.csv", index=False)

    print(f"\nWrote 3 messy tables to {OUT_DIR}/:")
    print(f"  customer_demographics.csv  : {demographics.shape}")
    print(f"  customer_subscription.csv  : {subscription.shape}")
    print(f"  customer_billing.csv       : {billing.shape}")


if __name__ == "__main__":
    main()