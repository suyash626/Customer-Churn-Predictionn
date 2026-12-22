
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📱",
    layout="wide"
)

@st.cache_resource
def load_models():
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    features = joblib.load("features.pkl")
    return model, scaler, features

@st.cache_data
def load_data():
    return pd.read_csv("customer_data.csv")

try:
    model, scaler, features = load_models()
    df = load_data()

    st.title("📱 Customer Churn Prediction System")
    st.write("Machine Learning Based Telecom Customer Churn Analysis")

    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", len(df))
    c2.metric("Churned Customers", int(df["churn"].sum()))
    c3.metric("Active Customers", int((df["churn"] == 0).sum()))
    c4.metric("Churn Rate", f'{df["churn"].mean()*100:.1f}%')

    st.divider()
    st.subheader("Predict Customer Churn")

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.slider("Tenure (Months)", 1, 60, 12)
        bill = st.number_input("Monthly Bill", 150, 900, 500)

    with col2:
        data_usage = st.number_input("Data Usage (GB)", 0.0, 30.0, 10.0)
        complaints = st.slider("Complaints in Last 3 Months", 0, 5, 1)

    with col3:
        recharge_gap = st.slider("Recharge Gap (Days)", 0, 45, 5)
        postpaid = st.selectbox("Customer Type", ["Prepaid", "Postpaid"])

    if st.button("Predict Churn", type="primary"):
        customer = pd.DataFrame([[
            tenure, bill, data_usage, complaints,
            recharge_gap, 1 if postpaid == "Postpaid" else 0
        ]], columns=features)

        scaled = scaler.transform(customer)
        probability = model.predict_proba(scaled)[0][1]

        st.subheader("Prediction Result")
        st.metric("Churn Probability", f"{probability*100:.2f}%")
        st.progress(float(probability))

        if probability >= 0.5:
            st.error("High Risk: Customer may leave.")
            st.write("Suggestion: Contact customer and offer suitable retention benefits.")
        elif probability >= 0.3:
            st.warning("Medium Risk: Customer needs attention.")
            st.write("Suggestion: Monitor customer activity.")
        else:
            st.success("Low Risk: Customer is likely to stay.")
            st.write("Suggestion: Continue regular customer support.")

    st.divider()
    st.subheader("Data Visualizations")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="churn", ax=ax)
    ax.set_xticks([0, 1], ["Stayed", "Churned"])
    ax.set_title("Customer Churn Distribution")
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots()
    sns.histplot(data=df, x="tenure_months", hue="churn", bins=15, ax=ax)
    ax.set_title("Tenure Distribution")
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="churn", y="monthly_bill", ax=ax)
    ax.set_xticks([0, 1], ["Stayed", "Churned"])
    ax.set_title("Monthly Bill vs Churn")
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("Customer Dataset")
    st.dataframe(df, use_container_width=True)

    st.caption("Educational project using simulated data.")

except Exception as e:
    st.error("Application could not load.")
    st.exception(e)

