"""
src/data_processing.py

Phase 2: Data Cleaning & Feature Engineering
---------------------------------------------
Reusable functions for the customer churn project. Called by both
src/train.py (training pipeline) and api/main.py (inference pipeline),
so nothing here should assume it's running inside a notebook.

Dataset: IBM/Kaggle Telco Customer Churn
https://www.kaggle.com/datasets/blastchar/telco-customer-churn
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Columns that are boolean-ish "Yes/No/No internet service" style service flags.
# Used both for one-hot encoding and for the engineered "num_services" feature.
SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

BINARY_YES_NO_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]

NOMINAL_CATEGORICAL_COLUMNS = [
    "gender",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend", "num_services"]

TARGET_COLUMN = "Churn"


# ---------------------------------------------------------------------------
# Loading + cleaning
# ---------------------------------------------------------------------------

def load_and_clean_data(path: str | Path) -> pd.DataFrame:
    """
    Load the raw Telco churn CSV and fix known data-quality issues.

    Fixes applied:
      - TotalCharges is stored as a string with some blank entries for
        customers with tenure == 0 (brand new customers). Coerce to numeric
        and fill those blanks with 0 (they've been charged nothing yet).
      - Drop customerID (not a feature, just an identifier).
      - Standardize Churn target to 0/1 int.

    Parameters
    ----------
    path : str or Path
        Path to the raw CSV, e.g. "data/raw/Telco-Customer-Churn.csv".

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe, ready for feature engineering.
    """
    path = Path(path)
    logger.info("Loading raw data from %s", path)
    df = pd.read_csv(path)

    n_rows_in = len(df)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges arrives as object dtype with some " " (blank) values.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing_total_charges = df["TotalCharges"].isna().sum()
    if n_missing_total_charges:
        logger.info(
            "Filling %d missing TotalCharges values with 0 (new customers, tenure=0)",
            n_missing_total_charges,
        )
        df["TotalCharges"] = df["TotalCharges"].fillna(0)

    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0}).astype(int)

    # Drop exact duplicate rows, if any.
    n_dupes = df.duplicated().sum()
    if n_dupes:
        logger.info("Dropping %d duplicate rows", n_dupes)
        df = df.drop_duplicates()

    logger.info("Loaded and cleaned %d rows (from %d raw rows)", len(df), n_rows_in)
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _bucket_tenure(tenure: pd.Series) -> pd.Series:
    """Bucket tenure (months) into 0-12, 12-24, 24-48, 48-60, 60-72."""
    bins = [-1, 12, 24, 48, 60, np.inf]
    labels = ["0-12mo", "12-24mo", "24-48mo", "48-60mo", "60-72mo"]
    return pd.cut(tenure, bins=bins, labels=labels)


def engineer_features(
    df: pd.DataFrame,
    fit_scaler: bool = True,
    scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Engineer features and encode/scale the dataframe for modeling.

    New features:
      - tenure_group: bucketed tenure (0-12mo, 12-24mo, ...)
      - avg_monthly_spend: TotalCharges / tenure (guards against tenure=0)
      - num_services: count of subscribed services across SERVICE_COLUMNS

    Encoding:
      - One-hot encode nominal categoricals (drop_first=True to avoid the
        dummy variable trap)
      - Map simple Yes/No columns to 1/0
      - tenure_group is one-hot encoded too (it's nominal once bucketed)

    Scaling:
      - StandardScaler fit on numeric columns. Pass fit_scaler=False and a
        previously-fit `scaler` at inference time so new data is scaled
        with the *training* distribution, not its own.

    Parameters
    ----------
    df : pd.DataFrame
        Output of load_and_clean_data(), or a single-row inference frame
        with the same raw columns (Churn column optional).
    fit_scaler : bool
        True during training (fits a new scaler). False during inference
        (must pass in the fitted `scaler` from training).
    scaler : StandardScaler, optional
        Required when fit_scaler=False.

    Returns
    -------
    (pd.DataFrame, StandardScaler)
        The engineered/encoded/scaled dataframe, and the fitted scaler
        (save this alongside the model so predict.py can reuse it).
    """
    if not fit_scaler and scaler is None:
        raise ValueError("Must pass a fitted `scaler` when fit_scaler=False")

    df = df.copy()

    # --- Engineered features -------------------------------------------------
    df["tenure_group"] = _bucket_tenure(df["tenure"])

    # avg_monthly_spend = TotalCharges / tenure, guard divide-by-zero for
    # brand new customers (tenure == 0) by using TotalCharges directly
    # (which is 0 for them anyway after cleaning).
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["TotalCharges"]
    )

    services_present = [c for c in SERVICE_COLUMNS if c in df.columns]
    df["num_services"] = (df[services_present] == "Yes").sum(axis=1)

    # --- Simple binary encoding ------------------------------------------
    # --- Simple binary encoding ------------------------------------------
    for col in BINARY_YES_NO_COLUMNS:
        if col in df.columns:
            df[col] = df[col].replace({"Yes": 1, "No": 0}).infer_objects(copy=False)

    if "gender" in df.columns:
        df["gender"] = df["gender"].replace({"Male": 1, "Female": 0}).infer_objects(copy=False)
        # gender is binary, not nominal -> pull it out of the one-hot list
        nominal_cols = [c for c in NOMINAL_CATEGORICAL_COLUMNS if c != "gender"]
    else:
        nominal_cols = list(NOMINAL_CATEGORICAL_COLUMNS)

    nominal_cols = [c for c in nominal_cols if c in df.columns]
    nominal_cols.append("tenure_group")

    df = pd.get_dummies(df, columns=nominal_cols, drop_first=True)

    # --- Scaling numeric columns ------------------------------------------
    numeric_cols_present = [c for c in NUMERIC_COLUMNS if c in df.columns]
    if fit_scaler:
        scaler = StandardScaler()
        df[numeric_cols_present] = scaler.fit_transform(df[numeric_cols_present])
        logger.info("Fit new StandardScaler on columns: %s", numeric_cols_present)
    else:
        df[numeric_cols_present] = scaler.transform(df[numeric_cols_present])
        logger.info("Applied existing StandardScaler on columns: %s", numeric_cols_present)

    return df, scaler


# ---------------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------------

def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split on the target column.

    Stratification matters here because Churn is imbalanced (~27/73) --
    a plain random split can accidentally skew that ratio between the
    train and test sets, which distorts evaluation metrics.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(
        "Split data: train=%d (%.1f%% churn) test=%d (%.1f%% churn)",
        len(X_train),
        y_train.mean() * 100,
        len(X_test),
        y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Convenience: end-to-end pipeline for scripts / quick checks
# ---------------------------------------------------------------------------

def run_pipeline(raw_csv_path: str | Path):
    """Load -> clean -> engineer -> split. Handy for manual testing."""
    df = load_and_clean_data(raw_csv_path)
    df_engineered, scaler = engineer_features(df, fit_scaler=True)
    X_train, X_test, y_train, y_test = split_data(df_engineered)
    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python data_processing.py <path_to_raw_csv>")
        sys.exit(1)

    run_pipeline(sys.argv[1])