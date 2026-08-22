"""
api/main.py

Phase 5: FastAPI prediction endpoint.

Loads the trained model artifacts once at startup and exposes a
/predict endpoint that reuses the exact same pipeline (engineer_features
-> predict) that src/predict.py uses for offline predictions, so
there's a single source of truth for inference logic.

Run from the project root with:
    uvicorn api.main:app --reload
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Make src/ importable (predict.py lives there, not inside api/)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from predict import predict, load_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts churn probability for Telco customers using a tuned XGBoost model.",
    version="1.0.0",
)

# Loaded once at startup, reused across all requests -- avoids reloading
# the model/scaler/columns from disk on every single call.
model, scaler, train_columns, threshold = None, None, None, None


@app.on_event("startup")
def startup_event():
    global model, scaler, train_columns, threshold
    logger.info("Loading model artifacts at startup...")
    model, scaler, train_columns, threshold = load_artifacts()
    logger.info("Model artifacts loaded successfully.")


class CustomerData(BaseModel):
    """
    Raw customer data, matching the original Telco CSV schema
    (minus customerID and Churn). Field validation here catches bad
    input before it ever reaches the model.
    """
    gender: str = Field(..., examples=["Female"])
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str = Field(..., examples=["Yes"])
    Dependents: str = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0)
    PhoneService: str = Field(..., examples=["Yes"])
    MultipleLines: str = Field(..., examples=["No"])
    InternetService: str = Field(..., examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., examples=["No"])
    OnlineBackup: str = Field(..., examples=["Yes"])
    DeviceProtection: str = Field(..., examples=["No"])
    TechSupport: str = Field(..., examples=["No"])
    StreamingTV: str = Field(..., examples=["Yes"])
    StreamingMovies: str = Field(..., examples=["No"])
    Contract: str = Field(..., examples=["Month-to-month"])
    PaperlessBilling: str = Field(..., examples=["Yes"])
    PaymentMethod: str = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: Optional[float] = Field(None, ge=0)


class PredictionResponse(BaseModel):
    churn_probability: float
    risk: str
    threshold_used: float


@app.get("/health")
def health_check():
    """Simple readiness check -- used by deployment platforms and uptime monitors."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerData):
    """Predict churn probability and risk label for a single customer."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet, try again shortly.")

    try:
        df = pd.DataFrame([customer.model_dump()])
        result = predict(df, model=model, scaler=scaler, train_columns=train_columns, threshold=threshold)
        row = result.iloc[0]
        return PredictionResponse(
            churn_probability=float(row["churn_probability"]),
            risk=row["risk"],
            threshold_used=threshold,
        )
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")