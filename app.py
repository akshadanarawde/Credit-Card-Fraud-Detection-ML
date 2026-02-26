import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide"
)

# ---------------------------
# DARK THEME STYLE
# ---------------------------
st.markdown("""
<style>
body {
    background-color: #0E1117;
    color: white;
}
.metric-card {
    background-color: #1c1f26;
    padding: 20px;
    border-radius: 15px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------
# LOAD MODEL
# ---------------------------
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# ---------------------------
# HEADER
# ---------------------------
st.title("💳 AI Fraud Monitoring System")
st.markdown("### Real-Time Transaction Risk Analysis")

# ---------------------------
# INPUT SECTION
# ---------------------------
st.sidebar.header("Transaction Details")

amount = st.sidebar.number_input("Amount", 0.0)
transaction_hour = st.sidebar.slider("Transaction Hour", 0, 23, 12)
foreign_transaction = st.sidebar.selectbox("Foreign Transaction", [0,1])
location_mismatch = st.sidebar.selectbox("Location Mismatch", [0,1])
device_trust_score = st.sidebar.slider("Device Trust Score", 0.0, 1.0, 0.5)
velocity_last_24h = st.sidebar.number_input("Transactions (24h)", 0)
cardholder_age = st.sidebar.number_input("Cardholder Age", 18, 100)

merchant_categories = [col.replace("merchant_category_", "") 
                       for col in feature_columns if "merchant_category_" in col]

merchant_category = st.sidebar.selectbox("Merchant Category", merchant_categories)

predict_btn = st.sidebar.button("Analyze Transaction")

# ---------------------------
# PREDICTION
# ---------------------------
if predict_btn:

    input_dict = {
        "amount": amount,
        "transaction_hour": transaction_hour,
        "foreign_transaction": foreign_transaction,
        "location_mismatch": location_mismatch,
        "device_trust_score": device_trust_score,
        "velocity_last_24h": velocity_last_24h,
        "cardholder_age": cardholder_age,
    }

    input_df = pd.DataFrame([input_dict])

    for col in feature_columns:
        if "merchant_category_" in col:
            input_df[col] = 1 if col == f"merchant_category_{merchant_category}" else 0

    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    fraud_prob = model.predict_proba(input_scaled)[0][1] * 100

    col1, col2, col3 = st.columns(3)

    # KPI Cards
    col1.metric("Transaction Amount", f"${amount}")
    col2.metric("Fraud Risk %", f"{fraud_prob:.2f}%")
    col3.metric("Transactions (24h)", velocity_last_24h)

    st.markdown("---")

    # Fraud Result
    if prediction == 1:
        st.error("🚨 HIGH RISK TRANSACTION DETECTED")
    else:
        st.success("✅ Transaction Appears Safe")

    # ---------------------------
    # GAUGE CHART
    # ---------------------------
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=fraud_prob,
        title={'text': "Fraud Risk Score"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "red"},
            'steps': [
                {'range': [0, 40], 'color': "green"},
                {'range': [40, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"},
            ],
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------
    # FEATURE IMPORTANCE
    # ---------------------------
    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).head(10)

    fig2 = px.bar(
        feat_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 10 Important Features"
    )

    st.plotly_chart(fig2, use_container_width=True)

# ---------------------------
# FOOTER
# ---------------------------
