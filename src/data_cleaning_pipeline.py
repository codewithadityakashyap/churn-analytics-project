"""
Week 2 — Data Acquisition, Cleaning & Preparation
Customer Churn Analytics Project — Streaming Subscription Service

Loads the public Telco Customer Churn dataset, generates a simulated
streaming-engagement dataset, merges the two, cleans them, engineers a
handful of extra features, and writes an analysis-ready CSV to
data/churn_data_cleaned.csv.

Run:
    python src/data_cleaning_pipeline.py
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TELCO_PATH = os.path.join(DATA_DIR, "telco_customer_churn.csv")
SIM_PATH = os.path.join(DATA_DIR, "simulated_streaming_data.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "churn_data_cleaned.csv")

RANDOM_STATE = 42


def generate_simulated_streaming_data(customer_ids, seed=RANDOM_STATE):
    """Generate streaming-specific engagement fields not present in the
    public Telco dataset, keyed on the same customerID."""
    rng = np.random.default_rng(seed)
    n = len(customer_ids)

    devices = rng.choice(
        ["Mobile", "Smart TV", "Web", "Tablet"], size=n, p=[0.35, 0.35, 0.2, 0.1]
    )
    # Right-skewed viewing hours: most people watch a moderate amount,
    # a smaller group watches a lot.
    weekly_viewing_hours = rng.gamma(shape=2.0, scale=4.0, size=n)
    support_tickets = rng.poisson(lam=0.8, size=n)
    avg_resolution_time = np.where(
        support_tickets > 0, rng.gamma(shape=2.0, scale=6.0, size=n), np.nan
    )
    buffering_events = rng.poisson(lam=1.5, size=n)
    on_discount = rng.choice([0, 1], size=n, p=[0.7, 0.3])

    sim = pd.DataFrame(
        {
            "customerID": customer_ids,
            "primary_device": devices,
            "weekly_viewing_hours": weekly_viewing_hours,
            "support_tickets": support_tickets,
            "avg_resolution_time": avg_resolution_time,
            "buffering_events": buffering_events,
            "on_discount": on_discount,
        }
    )

    # Introduce a handful of random gaps to mirror a real logging issue,
    # so the cleaning steps below have something to actually fix.
    gap_idx = rng.choice(n, size=max(1, n // 200), replace=False)
    sim.loc[gap_idx, "weekly_viewing_hours"] = np.nan

    return sim.drop_duplicates(subset="customerID", keep="first")


def load_and_merge():
    telco = pd.read_csv(TELCO_PATH)

    if os.path.exists(SIM_PATH):
        streaming = pd.read_csv(SIM_PATH)
    else:
        streaming = generate_simulated_streaming_data(telco["customerID"])
        streaming.to_csv(SIM_PATH, index=False)

    df = telco.merge(streaming, on="customerID", how="left")
    print(df.shape)
    return df


def profile(df):
    """Quick first pass: shape, dtypes, and missing-value counts."""
    df.info()
    print(df.isnull().sum().sort_values(ascending=False))


def handle_missing_values(df):
    # TotalCharges: blank for brand-new customers, so treat as zero billed
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Support resolution time: missing means no support contact at all
    df["has_support_history"] = df["avg_resolution_time"].notnull().astype(int)
    df["avg_resolution_time"] = df["avg_resolution_time"].fillna(0)

    # Viewing hours: fill with the median for the same device type
    df["weekly_viewing_hours"] = df.groupby("primary_device")[
        "weekly_viewing_hours"
    ].transform(lambda x: x.fillna(x.median()))

    # Payment method: fill with the most common value
    if df["PaymentMethod"].isnull().any():
        df["PaymentMethod"] = df["PaymentMethod"].fillna(df["PaymentMethod"].mode()[0])

    return df


def get_outlier_bounds(series, k=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def treat_outliers(df):
    for col in ["MonthlyCharges", "TotalCharges", "weekly_viewing_hours"]:
        lower, upper = get_outlier_bounds(df[col])
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"{col}: {n_outliers} outliers found (bounds: {lower:.1f} to {upper:.1f})")

    # Cap true data-entry errors instead of deleting the row.
    # weekly_viewing_hours outliers are left untouched — a small group of
    # legitimately heavy users, which is useful signal, not noise.
    lower, upper = get_outlier_bounds(df["MonthlyCharges"])
    df["MonthlyCharges"] = df["MonthlyCharges"].clip(lower=lower, upper=upper)

    return df


def fix_inconsistencies(df):
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip().str.title()

    if "InternetService" in df.columns:
        df["InternetService"] = df["InternetService"].replace(
            {"Dsl": "DSL", "Fiber Optic": "Fiber Optic"}
        )

    df = df.drop_duplicates(subset="customerID", keep="first")
    return df


def scale_numeric(df):
    numeric_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "weekly_viewing_hours",
        "avg_resolution_time",
    ]
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df


def engineer_features(df):
    df["tenure_bucket"] = pd.cut(
        df["tenure"], bins=[0, 12, 24, 48, 72], labels=["0-12m", "13-24m", "25-48m", "49-72m"]
    )
    return df


def encode_categoricals(df):
    cat_cols = [c for c in ["Contract", "PaymentMethod", "InternetService", "primary_device"] if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


def validate(df):
    assert df[["customerID", "Churn"]].isnull().sum().sum() == 0, "Missing IDs or labels found"
    assert df.shape[0] > 0, "Dataset is empty after cleaning"
    print("Validation passed. Final shape:", df.shape)


def main():
    df = load_and_merge()
    profile(df)

    df = handle_missing_values(df)
    df = treat_outliers(df)
    df = fix_inconsistencies(df)
    df = engineer_features(df)
    df = scale_numeric(df)
    df = encode_categoricals(df)

    validate(df)

    # Train/test split, stratified on churn, kept for downstream modeling
    X = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved cleaned dataset to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
