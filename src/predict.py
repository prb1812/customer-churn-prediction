"""
src/predict.py

Loads the trained model + scaler + training column list + chosen
decision threshold, and generates churn predictions for new customer
data. Will be reused by the FastAPI endpoint in Phase 5.
"""

import json
import logging

import joblib
import pandas as pd

from data_processing import engineer_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = "models/churn_model.pkl"
SCALER_PATH = "models/scaler.pkl"
COLUMNS_PATH = "models/train_columns.pkl"
CONFIG_PATH = "models/model_config.json"


def load_artifacts():
    """Load the trained model, fitted scaler, training columns, and threshold."""
    logger.info("Loading model artifacts")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    train_columns = joblib.load(COLUMNS_PATH)
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    threshold = config["threshold"]
    return model, scaler, train_columns, threshold


def _prepare_raw_input(data: dict | pd.DataFrame) -> pd.DataFrame:
    """
    Turn a single customer dict (or small DataFrame) into a dataframe
    that matches the raw schema load_and_clean_data() expects, so it
    can go straight into engineer_features().
    """
    df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Same TotalCharges fix as load_and_clean_data, in case a blank/string
    # value comes through the API.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    return df


def predict(
    data: dict | pd.DataFrame,
    model=None,
    scaler=None,
    train_columns=None,
    threshold: float = None,
) -> pd.DataFrame:
    """
    Predict churn probability + risk label for one or more new customers.

    Parameters
    ----------
    data : dict or pd.DataFrame
        Raw customer data using the same column names as the original
        CSV (minus the Churn column). A single customer can be passed
        as a plain dict.
    model, scaler, train_columns, threshold : optional
        Pass these in to avoid re-loading from disk on every call
        (e.g. from a FastAPI app that loads them once at startup).

    Returns
    -------
    pd.DataFrame
        The original input rows plus churn_probability and risk columns.
    """
    if model is None or scaler is None or train_columns is None or threshold is None:
        model, scaler, train_columns, threshold = load_artifacts()

    raw_df = _prepare_raw_input(data)
    X, _ = engineer_features(raw_df, fit_scaler=False, scaler=scaler)

    # One-hot encoding a small/new batch won't always produce the exact
    # same columns as training (e.g. a category that didn't appear).
    # Reindex to the training column set so the model sees a consistent shape.
    X = X.reindex(columns=train_columns, fill_value=0)

    logger.info(f"Generating predictions for {len(X)} row(s) at threshold={threshold}")
    probabilities = model.predict_proba(X)[:, 1]

    results = raw_df.copy()
    results["churn_probability"] = probabilities.round(3)
    results["risk"] = ["High" if p >= threshold else "Low" for p in probabilities]

    return results


if __name__ == "__main__":
    # Example: predict on a handful of raw rows pulled straight from the CSV
    sample = pd.read_csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(
        columns=["Churn"]
    ).head(5)
    output = predict(sample)
    logger.info(f"\n{output[['churn_probability', 'risk']]}")