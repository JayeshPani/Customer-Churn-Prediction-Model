import streamlit as st
import pandas as pd
import joblib

# Load model and feature columns
model = joblib.load("xgb_churn.pkl")
feature_columns = joblib.load("xgb_feature_columns.pkl")

st.title("📡 Telco Customer Churn Prediction App")
st.write("Enter customer details to predict churn probability.")

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["Yes", "No"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure in Months", min_value=0, max_value=100, value=12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        internet_service = st.selectbox("Internet Service", ["No", "DSL", "Fiber Optic"])
        internet_type = st.selectbox("Internet Type", ["DSL", "Fiber Optic", "Cable", "Unknown"])
        unlimited_data = st.selectbox("Unlimited Data", ["Yes", "No"])

    with col2:
        online_security = st.selectbox("Online Security", ["Yes", "No"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No"])
        device_protection = st.selectbox("Device Protection Plan", ["Yes", "No"])
        tech_support = st.selectbox("Premium Tech Support", ["Yes", "No"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No"])
        contract = st.selectbox("Contract", ["Month-to-Month", "One Year", "Two Year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Bank Withdrawal", "Credit Card", "Mailed Check", "Electronic Check"],
        )
        monthly_charge = st.number_input("Monthly Charge", 0.0, 300.0, 70.0)
        total_charges = st.number_input("Total Charges", 0.0, 10000.0, 2000.0)
        extra_data = st.number_input("Total Extra Data Charges", 0, 1000, 0)
        satisfaction = st.slider("Satisfaction Score", 1, 5, 3)

    submit = st.form_submit_button("Predict Churn")

if submit:
    input_data = {
        "Gender": gender,
        "Senior Citizen": senior,
        "Married": married,
        "Dependents": dependents,
        "Tenure in Months": tenure,
        "Phone Service": phone_service,
        "Internet Service": internet_service,
        "Internet Type": internet_type,
        "Online Security": online_security,
        "Online Backup": online_backup,
        "Device Protection Plan": device_protection,
        "Premium Tech Support": tech_support,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies,
        "Unlimited Data": unlimited_data,
        "Contract": contract,
        "Paperless Billing": paperless,
        "Payment Method": payment_method,
        "Monthly Charge": monthly_charge,
        "Total Charges": total_charges,
        "Total Extra Data Charges": extra_data,
        "Satisfaction Score": satisfaction,
    }

    df_input = pd.DataFrame([input_data])
    df_encoded = pd.get_dummies(df_input, drop_first=True)
    df_encoded = df_encoded.reindex(columns=feature_columns, fill_value=0)

    proba = model.predict_proba(df_encoded)[0, 1]
    label = "🔴 Likely to CHURN" if proba >= 0.5 else "🟢 Likely to STAY"

    st.subheader("Prediction Result")
    st.write(f"**Churn Probability:** `{proba:.2%}`")
    st.write(f"**Prediction:** {label}")

    if proba >= 0.5:
        st.warning("High churn risk! Consider retention actions.")
    else:
        st.success("Customer is stable.")
