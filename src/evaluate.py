"""
src/evaluate.py

Phase 4: Standalone evaluation script.

Reloads the saved model artifacts (model, scaler, training columns,
threshold), rebuilds the exact same held-out test split used in
src/train.py (same random_state), and reports metrics — so you can
verify performance any time without re-training, and generate the
numbers/plots to put in your README.

Run from the project root with:
    python src/evaluate.py
"""

import json
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data_processing import load_and_clean_data, engineer_features, split_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_DATA_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = "models/churn_model.pkl"
SCALER_PATH = "models/scaler.pkl"
COLUMNS_PATH = "models/train_columns.pkl"
CONFIG_PATH = "models/model_config.json"

REPORTS_DIR = Path("reports")
METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"


def load_test_split():
    """
    Rebuild the same held-out test set used during training.

    Uses the *saved* scaler (fit_scaler=False) rather than refitting one,
    so this evaluates against the exact artifact that will ship to
    production — not a freshly recomputed lookalike.
    """
    scaler = joblib.load(SCALER_PATH)
    train_columns = joblib.load(COLUMNS_PATH)

    df = load_and_clean_data(RAW_DATA_PATH)
    df_engineered, _ = engineer_features(df, fit_scaler=False, scaler=scaler)
    _, X_test, _, y_test = split_data(df_engineered)  # same test_size/random_state defaults as train.py

    # Safety net, same pattern as predict.py: guarantee identical column order/shape
    X_test = X_test.reindex(columns=train_columns, fill_value=0)
    return X_test, y_test


def compute_metrics(y_test, y_proba, threshold: float) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "pr_auc": round(average_precision_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def save_confusion_matrix_plot(y_test, y_proba, threshold: float, path: Path):
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix (threshold={threshold})")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Saved confusion matrix plot to {path}")


def main():
    REPORTS_DIR.mkdir(exist_ok=True)

    model = joblib.load(MODEL_PATH)
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    chosen_threshold = config["threshold"]

    X_test, y_test = load_test_split()
    y_proba = model.predict_proba(X_test)[:, 1]

    logger.info("=== Classification report at default threshold (0.5) ===")
    logger.info(f"\n{classification_report(y_test, (y_proba >= 0.5).astype(int))}")

    results = {
        "default_threshold": compute_metrics(y_test, y_proba, 0.5),
        "chosen_threshold": compute_metrics(y_test, y_proba, chosen_threshold),
    }

    logger.info(f"Default (0.5):        {results['default_threshold']}")
    logger.info(f"Chosen ({chosen_threshold}): {results['chosen_threshold']}")

    with open(METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved metrics to {METRICS_PATH}")

    save_confusion_matrix_plot(y_test, y_proba, chosen_threshold, CONFUSION_MATRIX_PATH)


if __name__ == "__main__":
    main()