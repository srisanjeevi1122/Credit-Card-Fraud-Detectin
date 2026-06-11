# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
@st.cache_resource
def load_artifacts():
    model = joblib.load('fraud_model.pkl')
    scaler = joblib.load('amount_scaler.pkl')
    return model, scaler

model, scaler = load_artifacts()

st.set_page_config(page_title="Fraud Detection", layout="wide")
st.title("💳 Credit Card Fraud Detection")
st.markdown("Upload a CSV file or enter a single transaction to classify as **Genuine** or **Fraud**.")

# Sidebar: manual entry
st.sidebar.header("Manual Transaction Entry")
with st.sidebar.form("manual_form"):
    amount = st.number_input("Amount ($)", min_value=0.0, value=50.0)
    st.write("PCA features (V1 to V28) – leave as 0 if unknown")
    cols = st.columns(4)
    v_vals = []
    for i in range(1, 29):
        with cols[(i-1)%4]:
            v_vals.append(st.number_input(f"V{i}", value=0.0, format="%.6f", key=f"v{i}"))
    submitted = st.form_submit_button("Classify")
    if submitted:
        data = {f'V{i}': v_vals[i-1] for i in range(1,29)}
        data['Amount'] = amount
        df = pd.DataFrame([data])
        df['Amount'] = scaler.transform(df[['Amount']])
        prob = model.predict_proba(df)[0, 1]
        pred = model.predict(df)[0]
        if pred == 1:
            st.sidebar.error(f"🚨 FRAUD – Probability: {prob:.2%}")
        else:
            st.sidebar.success(f"✅ GENUINE – Probability: {prob:.2%}")
        st.sidebar.progress(prob)

# Main: CSV upload
uploaded = st.file_uploader("Choose a CSV file", type="csv")
if uploaded:
    input_df = pd.read_csv(uploaded)
    required = [f'V{i}' for i in range(1,29)] + ['Amount']
    if all(col in input_df.columns for col in required):
        X_input = input_df[required].copy()
        X_input['Amount'] = scaler.transform(X_input[['Amount']])
        preds = model.predict(X_input)
        probs = model.predict_proba(X_input)[:, 1]
        input_df['Prediction'] = ['🚨 Fraud' if p==1 else '✅ Genuine' for p in preds]
        input_df['Fraud Probability'] = probs
        st.dataframe(input_df.style.format({'Fraud Probability': '{:.4f}'}))
        st.download_button("Download results", input_df.to_csv(index=False), "fraud_results.csv")
        st.metric("Total Fraud Alerts", sum(preds))
    else:
        st.error(f"Missing columns. Required: {required}")