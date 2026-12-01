import streamlit as st
import pandas as pd
import joblib

# Load your saved Random Forest model
model = joblib.load("reports/fraud_detection_rf_model.pkl")

st.title("Mobile Transaction Fraud Detector")
st.write(
    "Enter transaction details below to check if it is **Legitimate** or **Fraudulent**."
)

# User inputs
step = st.number_input("Time Step (Hour)", min_value=1, value=1)
tx_type = st.selectbox(
    "Transaction Type", ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"]
)
amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=10000.0)
oldbalanceOrg = st.number_input("Sender Old Balance ($)", min_value=0.0, value=10000.0)
newbalanceOrig = st.number_input("Sender New Balance ($)", min_value=0.0, value=0.0)
oldbalanceDest = st.number_input("Receiver Old Balance ($)", min_value=0.0, value=0.0)
newbalanceDest = st.number_input("Receiver New Balance ($)", min_value=0.0, value=0.0)

if st.button("Check Transaction"):
    # Calculate the same engineered features from your notebook
    orig_balance_error = newbalanceOrig + amount - oldbalanceOrg
    dest_balance_error = oldbalanceDest + amount - newbalanceDest

    # Build the input row
    input_data = pd.DataFrame(
        [
            {
                "step": step,
                "amount": amount,
                "oldbalanceOrg": oldbalanceOrg,
                "newbalanceOrig": newbalanceOrig,
                "oldbalanceDest": oldbalanceDest,
                "newbalanceDest": newbalanceDest,
                "orig_balance_error": orig_balance_error,
                "dest_balance_error": dest_balance_error,
                "type_CASH_OUT": 1 if tx_type == "CASH_OUT" else 0,
                "type_DEBIT": 1 if tx_type == "DEBIT" else 0,
                "type_PAYMENT": 1 if tx_type == "PAYMENT" else 0,
                "type_TRANSFER": 1 if tx_type == "TRANSFER" else 0,
            }
        ]
    )

    # Ensure exact column order matches what the model was trained on
    input_data = input_data[model.feature_names_in_]

    # Predict
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(
            f"FRAUDULENT TRANSACTION DETECTED (Fraud Probability: {probability:.2%})"
        )
    else:
        st.success(f"LEGITIMATE TRANSACTION (Fraud Probability: {probability:.2%})")
