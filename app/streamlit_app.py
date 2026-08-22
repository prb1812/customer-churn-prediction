"""
app/streamlit_app.py

Phase 6: Interactive Streamlit demo.

Lets someone fill in a customer profile and see:
  - Churn probability
  - Risk label (High/Low, using the tuned threshold)
  - A SHAP waterfall plot explaining which features drove the prediction

Run from the project root with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from predict import load_artifacts, predict
from data_processing import engineer_features

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


model, scaler, train_columns, threshold = get_artifacts()

st.title("📉 Customer Churn Predictor")
st.write(
    "Fill in a customer's details to predict their likelihood of churning, "
    "and see which factors drive that prediction."
)

with st.form("customer_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    with col2:
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0, step=1.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=840.0, step=1.0)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    customer = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    result = predict(customer, model=model, scaler=scaler, train_columns=train_columns, threshold=threshold)
    probability = result.iloc[0]["churn_probability"]
    risk = result.iloc[0]["risk"]

    st.divider()
    col1, col2 = st.columns(2)
    col1.metric("Churn Probability", f"{probability:.1%}")
    col2.metric("Risk Level", risk, delta=None)

    if risk == "High":
        st.warning(f"⚠️ This customer is flagged as **High risk** (threshold: {threshold}).")
    else:
        st.success(f"✅ This customer is flagged as **Low risk** (threshold: {threshold}).")

    # --- SHAP explanation for this specific prediction ---
    st.subheader("Why this prediction?")
    with st.spinner("Computing SHAP explanation..."):
        raw_df = pd.DataFrame([customer])
        X, _ = engineer_features(raw_df, fit_scaler=False, scaler=scaler)
        X = X.reindex(columns=train_columns, fill_value=0)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X)

        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.waterfall(shap_values[0], max_display=10, show=False)
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "Red bars push the prediction toward churn; blue bars push it away. "
        "Bar length shows how much each feature influenced this specific prediction."
    )