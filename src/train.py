"""
src/train.py

Phase 4: Runs the full training pipeline that was developed in
notebooks/02_modeling.ipynb, as a single reusable script:

    load -> clean -> engineer features -> split -> tune XGBoost ->
    evaluate -> pick decision threshold -> save model + scaler +
    training columns + config

Run from the project root with:
    python src/train.py
"""

import json
import logging

import joblib
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from xgboost import XGBClassifier

from data_processing import load_and_clean_data, engineer_features, split_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_DATA_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = "models/churn_model.pkl"
SCALER_PATH = "models/scaler.pkl"
COLUMNS_PATH = "models/train_columns.pkl"
CONFIG_PATH = "models/model_config.json"

# This was chosen in 02_modeling.ipynb after sweeping thresholds and
# comparing precision/recall trade-offs (see Phase 3 write-up).
FINAL_THRESHOLD = 0.30

XGB_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7, 10],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}


def tune_model(X_train, y_train) -> XGBClassifier:
    """
    Tune an XGBoost classifier with RandomizedSearchCV, optimizing for
    recall (catching churners matters more than avoiding false alarms
    for this business problem -- see Phase 3 notes).
    """
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    logger.info(f"Class imbalance ratio (scale_pos_weight): {scale_pos_weight:.2f}")

    xgb_base = XGBClassifier(
        scale_pos_weight=scale_pos_weight, eval_metric="logloss", random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    logger.info("Running RandomizedSearchCV (this can take a few minutes)...")
    search = RandomizedSearchCV(
        xgb_base,
        XGB_PARAM_GRID,
        cv=cv,
        scoring="recall",
        n_iter=20,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    logger.info(f"Best params found: {search.best_params_}")
    return search.best_estimator_


def evaluate_at_threshold(y_test, y_proba, threshold: float):
    """Log precision/recall/F1/confusion matrix at a specific decision threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    p = precision_score(y_test, y_pred)
    r = recall_score(y_test, y_pred)
    f = f1_score(y_test, y_pred)
    logger.info(f"Threshold={threshold:.2f} | precision={p:.2f} recall={r:.2f} f1={f:.2f}")
    logger.info(f"Confusion matrix:\n{confusion_matrix(y_test, y_pred)}")
    return p, r, f


def main():
    # 1-2. Load, clean, engineer features
    df = load_and_clean_data(RAW_DATA_PATH)
    df_engineered, scaler = engineer_features(df, fit_scaler=True)

    # 3. Stratified train/test split
    X_train, X_test, y_train, y_test = split_data(df_engineered)

    # 4. Hyperparameter-tune XGBoost
    model = tune_model(X_train, y_train)

    # 5. Evaluate at default 0.5 threshold
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred_default = model.predict(X_test)
    logger.info("=== Evaluation at default threshold (0.5) ===")
    logger.info(f"\n{classification_report(y_test, y_pred_default)}")
    logger.info(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    # 6. Evaluate at the chosen threshold (0.30 -- prioritizes recall)
    logger.info(f"=== Evaluation at chosen threshold ({FINAL_THRESHOLD}) ===")
    evaluate_at_threshold(y_test, y_proba, FINAL_THRESHOLD)

    # 7. Save model, scaler, training columns, and config
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(list(X_train.columns), COLUMNS_PATH)
    with open(CONFIG_PATH, "w") as f:
        json.dump({"threshold": FINAL_THRESHOLD}, f)

    logger.info(f"Model saved to {MODEL_PATH}")
    logger.info(f"Scaler saved to {SCALER_PATH}")
    logger.info(f"Training columns saved to {COLUMNS_PATH}")
    logger.info(f"Config saved to {CONFIG_PATH}")


if __name__ == "__main__":
    main()