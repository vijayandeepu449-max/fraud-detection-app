import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Mobile Fraud Operations Console",
    page_icon="🛡️",
    layout="wide",
)


# Load and cache the trained Random Forest model
@st.cache_resource
def load_model():
    return joblib.load("reports/fraud_detection_rf_model.pkl")


model = load_model()


# Feature engineering pipeline matching the training notebook
def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["orig_balance_error"] = (
        data["newbalanceOrig"] + data["amount"] - data["oldbalanceOrg"]
    )
    data["dest_balance_error"] = (
        data["oldbalanceDest"] + data["amount"] - data["newbalanceDest"]
    )
    data = pd.get_dummies(data, columns=["type"])
    return data.reindex(columns=model.feature_names_in_, fill_value=0)


# Initialize session state
defaults = {
    "step": 1,
    "tx_type": "TRANSFER",
    "amount": 250000.0,
    "oldbalanceOrg": 250000.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "audit_log": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def set_fraud_preset():
    st.session_state.update(
        {
            "step": 1,
            "tx_type": "TRANSFER",
            "amount": 250000.0,
            "oldbalanceOrg": 250000.0,
            "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
        }
    )


def set_cashout_preset():
    st.session_state.update(
        {
            "step": 4,
            "tx_type": "CASH_OUT",
            "amount": 180000.0,
            "oldbalanceOrg": 180000.0,
            "newbalanceOrig": 0.0,
            "oldbalanceDest": 15000.0,
            "newbalanceDest": 15000.0,
        }
    )


def set_legit_preset():
    st.session_state.update(
        {
            "step": 12,
            "tx_type": "PAYMENT",
            "amount": 145.50,
            "oldbalanceOrg": 5200.0,
            "newbalanceOrig": 5054.50,
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
        }
    )


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("Demo Scenarios")
    st.caption("Load pre-configured transactions with one click:")
    st.button("Load Fraudulent TRANSFER", on_click=set_fraud_preset)
    st.button("Load Fraudulent CASH_OUT", on_click=set_cashout_preset)
    st.button("Load Legitimate PAYMENT", on_click=set_legit_preset)

    st.divider()
    st.header("Model Sensitivity")
    threshold = st.slider(
        "Fraud Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Transactions with fraud probability at or above this cutoff are flagged as FRAUD.",
    )
    if threshold < 0.40:
        st.caption(
            "Mode: **High Sensitivity** (Catches more edge cases, higher alert volume)"
        )
    elif threshold > 0.60:
        st.caption("Mode: **Strict Precision** (Flags only high-confidence fraud)")
    else:
        st.caption("Mode: **Balanced** (Default optimal threshold)")

    st.divider()
    st.subheader("Deployment Info")
    st.write("**Model:** Random Forest (100 trees)")
    st.write("**Test ROC-AUC:** 1.0000")
    st.write("**Audit Log Count:**", len(st.session_state["audit_log"]))

# --- HEADER ---
st.title("Mobile Financial Transaction Fraud Operations Console")
st.write(
    "Real-time risk scoring, sensitivity simulation, audit logging, and batch CSV detection."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Real-Time Risk Analyzer",
        "2. Investigation Audit Log",
        "3. Batch CSV Scanner",
        "4. Financial ROI & Model Insights",
    ]
)

# ==========================================
# TAB 1: REAL-TIME RISK ANALYZER
# ==========================================
with tab1:
    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        st.subheader("Transaction Input")
        c1, c2 = st.columns(2)
        with c1:
            step = st.number_input("Time Step (Hour)", min_value=1, key="step")
            amount = st.number_input(
                "Transaction Amount ($)", min_value=0.0, key="amount"
            )
            oldbalanceOrg = st.number_input(
                "Sender Old Balance ($)", min_value=0.0, key="oldbalanceOrg"
            )
            oldbalanceDest = st.number_input(
                "Receiver Old Balance ($)", min_value=0.0, key="oldbalanceDest"
            )
        with c2:
            tx_type = st.selectbox(
                "Transaction Type",
                ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"],
                key="tx_type",
            )
            newbalanceOrig = st.number_input(
                "Sender New Balance ($)", min_value=0.0, key="newbalanceOrig"
            )
            newbalanceDest = st.number_input(
                "Receiver New Balance ($)", min_value=0.0, key="newbalanceDest"
            )

        log_clicked = st.button("Log Decision to Audit Trail", type="primary")

    with col_right:
        st.subheader("Live Risk Evaluation")
        raw_input = pd.DataFrame(
            [
                {
                    "step": step,
                    "type": tx_type,
                    "amount": amount,
                    "oldbalanceOrg": oldbalanceOrg,
                    "newbalanceOrig": newbalanceOrig,
                    "oldbalanceDest": oldbalanceDest,
                    "newbalanceDest": newbalanceDest,
                }
            ]
        )

        features = prepare_features(raw_input)
        probability = float(model.predict_proba(features)[0][1])
        is_fraud = probability >= threshold

        orig_err = float(features["orig_balance_error"].iloc[0])
        dest_err = float(features["dest_balance_error"].iloc[0])

        if probability >= 0.75:
            risk_tier = "CRITICAL"
        elif probability >= threshold:
            risk_tier = "HIGH"
        elif probability >= 0.25:
            risk_tier = "MODERATE"
        else:
            risk_tier = "LOW"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fraud Probability", f"{probability:.1%}")
        m2.metric("Risk Tier", risk_tier)
        m3.metric("Sender Error", f"${orig_err:,.2f}")
        m4.metric("Receiver Error", f"${dest_err:,.2f}")

        st.progress(probability)

        if is_fraud:
            st.error(
                f"ALERT: FRAUDULENT TRANSACTION DETECTED (Score: {probability:.2%} vs Threshold: {threshold:.0%})"
            )
        else:
            st.success(
                f"CLEARED: LEGITIMATE TRANSACTION (Score: {probability:.2%} vs Threshold: {threshold:.0%})"
            )

        if log_clicked:
            st.session_state["audit_log"].insert(
                0,
                {
                    "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Type": tx_type,
                    "Amount ($)": round(amount, 2),
                    "Sender Error ($)": round(orig_err, 2),
                    "Receiver Error ($)": round(dest_err, 2),
                    "Fraud Prob": f"{probability:.2%}",
                    "Threshold": f"{threshold:.0%}",
                    "Decision": "FRAUD" if is_fraud else "LEGITIMATE",
                },
            )
            st.toast("Transaction saved to Investigation Audit Log!")

        with st.expander("Decision Breakdown & Engineered Indicators", expanded=True):
            if tx_type in ["TRANSFER", "CASH_OUT"]:
                st.write(
                    f"• **Channel Risk:** `{tx_type}` is an active fraud vector in historical data."
                )
            else:
                st.write(
                    f"• **Channel Risk:** `{tx_type}` shows zero historical fraud occurrences."
                )

            if abs(orig_err) > 0.01 or abs(dest_err) > 0.01:
                st.write(
                    f"• **Accounting Anomaly:** Balance math fails to reconcile "
                    f"(Sender discrepancy: `${orig_err:,.2f}`, Receiver discrepancy: `${dest_err:,.2f}`)."
                )
            else:
                st.write(
                    "• **Accounting Check:** Sender and receiver balances reconcile cleanly."
                )

            if oldbalanceOrg > 0 and newbalanceOrig == 0 and amount == oldbalanceOrg:
                st.write(
                    "• **Account Drain Pattern:** Transaction empties 100% of the sender's balance."
                )

    st.divider()
    st.subheader("What-If Sensitivity Curve: Impact of Transaction Amount")
    st.caption(
        "Simulates how fraud probability changes across 10 different dollar amounts while keeping other fields constant."
    )

    max_sim_amount = max(amount * 2, 500000.0)
    sim_amounts = np.linspace(100.0, max_sim_amount, 10)
    sim_rows = pd.DataFrame(
        [
            {
                "step": step,
                "type": tx_type,
                "amount": float(a),
                "oldbalanceOrg": oldbalanceOrg,
                "newbalanceOrig": newbalanceOrig,
                "oldbalanceDest": oldbalanceDest,
                "newbalanceDest": newbalanceDest,
            }
            for a in sim_amounts
        ]
    )

    sim_probs = model.predict_proba(prepare_features(sim_rows))[:, 1]
    sim_chart_df = pd.DataFrame(
        {
            "Simulated Amount ($)": [round(a, 0) for a in sim_amounts],
            "Fraud Probability": sim_probs,
        }
    ).set_index("Simulated Amount ($)")

    st.line_chart(sim_chart_df)

# ==========================================
# TAB 2: INVESTIGATION AUDIT LOG
# ==========================================
with tab2:
    st.subheader("Session Investigation Audit Trail")
    st.write(
        "Review all transactions logged during this session and export reports for compliance review."
    )

    if len(st.session_state["audit_log"]) == 0:
        st.info(
            "No transactions logged yet. Go to **1. Real-Time Risk Analyzer** and click **Log Decision to Audit Trail**."
        )
    else:
        log_df = pd.DataFrame(st.session_state["audit_log"])
        total_logged = len(log_df)
        fraud_logged = int((log_df["Decision"] == "FRAUD").sum())
        blocked_value = float(
            log_df.loc[log_df["Decision"] == "FRAUD", "Amount ($)"].sum()
        )

        a1, a2, a3 = st.columns(3)
        a1.metric("Logged Decisions", total_logged)
        a2.metric("Fraud Alerts Logged", fraud_logged)
        a3.metric("Flagged Volume ($)", f"${blocked_value:,.2f}")

        st.dataframe(log_df)

        btn_c1, btn_c2 = st.columns([1, 4])
        with btn_c1:
            st.download_button(
                label="Download Audit Log (CSV)",
                data=log_df.to_csv(index=False),
                file_name="fraud_audit_log.csv",
                mime="text/csv",
            )
        with btn_c2:
            if st.button("Clear Audit Log"):
                st.session_state["audit_log"] = []
                st.rerun()

# ==========================================
# TAB 3: BATCH CSV SCANNER
# ==========================================
with tab3:
    st.subheader("Bulk Transaction CSV Scanner")
    st.write(
        "Upload a CSV file of mobile transactions to score every row using your current threshold."
    )

    sample_csv_df = pd.DataFrame(
        [
            {
                "step": 1,
                "type": "TRANSFER",
                "amount": 181.0,
                "oldbalanceOrg": 181.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            },
            {
                "step": 1,
                "type": "PAYMENT",
                "amount": 9839.64,
                "oldbalanceOrg": 170136.0,
                "newbalanceOrig": 160296.36,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            },
            {
                "step": 2,
                "type": "CASH_OUT",
                "amount": 450000.0,
                "oldbalanceOrg": 450000.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 12000.0,
                "newbalanceDest": 12000.0,
            },
            {
                "step": 5,
                "type": "CASH_IN",
                "amount": 2500.0,
                "oldbalanceOrg": 10000.0,
                "newbalanceOrig": 12500.0,
                "oldbalanceDest": 5000.0,
                "newbalanceDest": 2500.0,
            },
            {
                "step": 8,
                "type": "TRANSFER",
                "amount": 920000.0,
                "oldbalanceOrg": 920000.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            },
        ]
    )

    st.download_button(
        label="Download Sample Test CSV",
        data=sample_csv_df.to_csv(index=False),
        file_name="sample_transactions.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        required_cols = {
            "step",
            "type",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
        }

        if not required_cols.issubset(batch_df.columns):
            st.error(
                f"Missing required columns: {required_cols - set(batch_df.columns)}"
            )
        else:
            batch_features = prepare_features(batch_df)
            probs = model.predict_proba(batch_features)[:, 1]
            batch_df["Orig_Balance_Error"] = batch_features["orig_balance_error"].round(
                2
            )
            batch_df["Dest_Balance_Error"] = batch_features["dest_balance_error"].round(
                2
            )
            batch_df["Fraud_Probability"] = probs.round(4)
            batch_df["Decision"] = [
                "FRAUD" if p >= threshold else "LEGITIMATE" for p in probs
            ]

            total_tx = len(batch_df)
            fraud_tx = int((batch_df["Decision"] == "FRAUD").sum())
            fraud_amt = float(
                batch_df.loc[batch_df["Decision"] == "FRAUD", "amount"].sum()
            )

            k1, k2, k3 = st.columns(3)
            k1.metric("Transactions Scanned", f"{total_tx:,}")
            k2.metric("Fraudulent Alerts", f"{fraud_tx:,}")
            k3.metric("Flagged Fraud Value", f"${fraud_amt:,.2f}")

            filter_choice = st.radio(
                "Filter Results:",
                ["All Transactions", "Fraud Only", "Legitimate Only"],
                horizontal=True,
            )
            if filter_choice == "Fraud Only":
                view_df = batch_df[batch_df["Decision"] == "FRAUD"]
            elif filter_choice == "Legitimate Only":
                view_df = batch_df[batch_df["Decision"] == "LEGITIMATE"]
            else:
                view_df = batch_df

            st.dataframe(view_df)

            st.download_button(
                label="Download Scored CSV Report",
                data=batch_df.to_csv(index=False),
                file_name="scored_transactions_report.csv",
                mime="text/csv",
            )

# ==========================================
# TAB 4: FINANCIAL ROI & MODEL INSIGHTS
# ==========================================
with tab4:
    st.subheader("Interactive Financial Impact Simulator (20% Holdout Test Set)")
    st.write(
        "Adjust operational assumptions below to see how review overhead and prevention rates affect net savings."
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        recovery_rate = st.slider("Real-Time Block Efficiency (%)", 50, 100, 100)
    with s2:
        review_cost = st.slider("Manual Review Cost per Alert ($)", 0, 50, 10)
    with s3:
        sim_fp_alerts = st.slider("Simulated False Positive Alerts", 0, 100, 0)

    base_prevented = 235430525.04
    base_missed = 416001.33

    effective_prevented = base_prevented * (recovery_rate / 100.0)
    unblocked_loss = base_missed + (base_prevented - effective_prevented)
    review_overhead = sim_fp_alerts * review_cost
    net_impact = effective_prevented - unblocked_loss - review_overhead

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Fraud Prevented (TP)", f"${effective_prevented:,.2f}")
    f2.metric("Total Fraud Loss (FN)", f"${unblocked_loss:,.2f}")
    f3.metric("Alert Review Cost (FP)", f"${review_overhead:,.2f}")
    f4.metric("Net Financial Impact", f"${net_impact:,.2f}")

    st.divider()
    col_m1, col_m2 = st.columns([1.1, 1], gap="large")

    with col_m1:
        st.subheader("Capstone Model Benchmark Comparison")
        benchmark_df = pd.DataFrame(
            [
                {
                    "Model": "Logistic Regression",
                    "ROC-AUC": 0.9913,
                    "False Positives": "Low",
                    "Status": "Baseline",
                },
                {
                    "Model": "Random Forest",
                    "ROC-AUC": 1.0000,
                    "False Positives": "0",
                    "Status": "Deployed",
                },
                {
                    "Model": "Gradient Boosting",
                    "ROC-AUC": 1.0000,
                    "False Positives": "0",
                    "Status": "Runner-Up",
                },
            ]
        )
        st.table(benchmark_df)

    with col_m2:
        st.subheader("Top Fraud Indicators (Feature Importance)")
        importance_df = (
            pd.DataFrame(
                {
                    "Feature": model.feature_names_in_,
                    "Importance": model.feature_importances_,
                }
            )
            .sort_values("Importance", ascending=False)
            .set_index("Feature")
        )
        st.bar_chart(importance_df)
