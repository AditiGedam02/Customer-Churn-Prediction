import streamlit as st
import numpy as np
import pandas as pd
import pickle

# Load model and feature names
model = pickle.load(open("model/churn_model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))
feature_names = pickle.load(open("model/feature_names.pkl", "rb"))

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("Customer Churn Prediction")

st.write("Predict whether a customer will churn based on details.")

# User inputs
tenure = st.number_input("Tenure (months)", 0, 100, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 800.0)

contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)

# Create empty input with all features = 0
input_data = pd.DataFrame(0, index=[0], columns=feature_names)

# Fill numeric features
input_data["tenure"] = tenure
input_data["MonthlyCharges"] = monthly_charges
input_data["TotalCharges"] = total_charges

# Fill categorical features (only if they exist)
if f"Contract_{contract}" in input_data.columns:
    input_data[f"Contract_{contract}"] = 1

if f"InternetService_{internet}" in input_data.columns:
    input_data[f"InternetService_{internet}"] = 1

if f"PaymentMethod_{payment}" in input_data.columns:
    input_data[f"PaymentMethod_{payment}"] = 1

# Predict
if st.button("Predict Churn"):
    df_scaled = scaler.transform(input_data)
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("Customer is likely to CHURN")
    else:
        st.success("Customer is likely to STAY")


st.subheader("Upload Customer Data (CSV)")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    df_scaled = scaler.transform(df)
    df["Churn Probability"] = model.predict_proba(df_scaled)[:, 1]
    df["Churn Prediction"] = model.predict(df_scaled)

    st.dataframe(df)

    st.download_button(
        "⬇Download Results",
        df.to_csv(index=False),
        "churn_predictions.csv"
    )
