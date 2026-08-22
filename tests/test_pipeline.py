"""
tests/test_pipeline.py

Basic pytest coverage for the churn prediction pipeline.
Run from the project root with:
    pytest tests/ -v
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

# Make src/ importable when running pytest from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_processing import load_and_clean_data, engineer_features, split_data
from predict import predict, load_artifacts

RAW_DATA_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"


@pytest.fixture(scope="module")
def cleaned_df():
    return load_and_clean_data(RAW_DATA_PATH)


@pytest.fixture(scope="module")
def engineered(cleaned_df):
    df_engineered, scaler = engineer_features(cleaned_df, fit_scaler=True)
    return df_engineered, scaler


def test_engineer_features_produces_no_nulls(engineered):
    """engineer_features() should never leave NaNs in the output."""
    df_engineered, _ = engineered
    null_counts = df_engineered.isnull().sum()
    assert null_counts.sum() == 0, f"Found nulls in columns:\n{null_counts[null_counts > 0]}"


def test_split_is_stratified(engineered):
    """Train and test churn rates should be close to the overall churn rate."""
    df_engineered, _ = engineered
    X_train, X_test, y_train, y_test = split_data(df_engineered)

    overall_rate = df_engineered["Churn"].mean()
    train_rate = y_train.mean()
    test_rate = y_test.mean()

    # Stratified splits should match the overall rate within a small tolerance.
    assert abs(train_rate - overall_rate) < 0.02
    assert abs(test_rate - overall_rate) < 0.02


def test_model_artifacts_load_without_error():
    """The saved model, scaler, columns, and config should all load cleanly."""
    model, scaler, train_columns, threshold = load_artifacts()
    assert model is not None
    assert scaler is not None
    assert isinstance(train_columns, list) and len(train_columns) > 0
    assert 0 <= threshold <= 1


def test_predict_returns_valid_probability():
    """predict() should return a churn_probability between 0 and 1, and a risk label."""
    sample = pd.read_csv(RAW_DATA_PATH).drop(columns=["Churn"]).head(3)
    output = predict(sample)

    assert "churn_probability" in output.columns
    assert "risk" in output.columns
    assert output["churn_probability"].between(0, 1).all()
    assert set(output["risk"].unique()).issubset({"High", "Low"})