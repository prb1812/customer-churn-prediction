# Customer Churn Prediction

Predicts the probability that a telecom customer will churn, using a tuned XGBoost model with SHAP explainability, served via a FastAPI backend and an interactive Streamlit demo.

**Live demo:** [Streamlit app](#) &nbsp;|&nbsp; **API:** [FastAPI docs](#) *(add your links once deployed)*

## Problem Statement

Customer churn is expensive to replace and cheap to prevent — flagging at-risk customers early lets a business intervene (discounts, outreach, retention offers) before they leave. This project predicts churn probability per customer and explains *why* using SHAP, so retention teams get both a prioritized list and a reason to act on.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM/Kaggle) — ~7,000 customers, mix of numeric (tenure, monthly charges) and categorical (contract type, internet service, payment method) features. Target class is imbalanced (~27% churn).

## Approach

1. **EDA** — explored churn rate by contract type, tenure, and payment method
2. **Feature engineering** — tenure buckets, average monthly spend, service bundle counts
3. **Modeling** — compared Logistic Regression, Random Forest, and XGBoost with `StratifiedKFold` cross-validation
4. **Imbalance handling** — evaluated `class_weight='balanced'`, SMOTE, and threshold tuning
5. **Explainability** — SHAP for global feature importance and per-customer predictions

## Key Results

| Threshold | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.50 (default) | 0.50 | 0.80 | 0.62 | 0.838 |
| **0.30 (chosen)** | **0.38** | **0.96** | **0.54** | **0.838** |

**Why threshold 0.3:** for churn, missing a customer who *would* leave (false negative) is more costly than a wasted retention offer to someone who wouldn't have left (false positive). Lowering the threshold to 0.3 pushes recall to 96% — the model catches nearly every at-risk customer — at the cost of more false alarms. That trade-off fits a business where the retention offer is cheap relative to losing the customer.

![SHAP Summary Plot](models/shap_summary_plot.png)
![SHAP Waterfall Example](models/shap_waterfall_example.png)

## Tech Stack

Python · pandas · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · SHAP · FastAPI · Pydantic · Streamlit · Docker · GitHub Actions · Render · Hugging Face Spaces

## How to Run Locally

```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv venv
source venv/bin/activate   # venv\Scripts\activate on Windows
pip install -r requirements.txt

# Retrain the model (optional, artifacts already in models/)
python src/train.py

# Run the API
uvicorn api.main:app --reload
# then open http://localhost:8000/docs

# Run the Streamlit demo
streamlit run app/streamlit_app.py
```

Or with Docker:
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Project Structure

```
customer-churn-prediction/
├── data/               # raw and processed data
├── notebooks/          # EDA and modeling exploration
├── src/                # data_processing, train, predict, evaluate
├── models/             # saved model, scaler, SHAP plots
├── api/                # FastAPI prediction service
├── app/                # Streamlit demo
├── tests/              # pytest suite
├── reports/            # evaluation metrics, confusion matrix
├── Dockerfile
└── requirements.txt
```

## Future Improvements

- Model monitoring for feature/prediction drift once in production
- A/B test the retention intervention triggered by high-risk flags to measure real business impact
- Expand feature set with usage/behavioral data beyond the static Telco snapshot
- Add authentication and rate limiting to the API before any real deployment
