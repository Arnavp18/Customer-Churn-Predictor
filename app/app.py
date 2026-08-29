"""
Customer Churn Predictor - Streamlit App
Run with: streamlit run app/app.py
"""

import os
import sys
import json
import joblib
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from predict import ChurnPredictor
from business import classify_risk, revenue_at_risk, retention_priority, recommend_action

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


@st.cache_resource
def load_predictor():
    return ChurnPredictor()


@st.cache_data
def load_scored_customers():
    return pd.read_csv(os.path.join(DATA_DIR, "scored_customers.csv"))


@st.cache_data
def load_summary():
    with open(os.path.join(DATA_DIR, "dashboard_summary.json")) as f:
        return json.load(f)


@st.cache_data
def load_metrics():
    with open(os.path.join(MODELS_DIR, "final_metrics.json")) as f:
        return json.load(f)


def risk_color(risk):
    return {"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"}[risk]


page = st.sidebar.radio("Navigate", ["🔮 Predict Churn", "📊 Business Dashboard"])

st.sidebar.markdown("---")
st.sidebar.caption(
    "Customer Churn Predictor — trained on the IBM Telco Customer Churn dataset "
    "(7,043 customers). Predictions come from a tuned Logistic Regression model, "
    "explained with SHAP."
)

if page == "🔮 Predict Churn":
    st.title("📉 Customer Churn Predictor")
    st.caption("Enter a customer's profile to estimate their churn risk and get a retention recommendation.")

    predictor = load_predictor()

    col1, col2, col3 = st.columns(3)
    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 4)
        monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 93.0)
        total_charges = st.number_input("Total Charges to Date ($)", 0.0, 9000.0, float(tenure * monthly_charges))
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
    with col2:
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    with col3:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Has Partner", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    if st.button("PREDICT CHURN", type="primary", use_container_width=True):
        service_flags = [online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies]
        num_services = sum(1 for s in service_flags if s == "Yes")

        row = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "avg_spend": total_charges / max(tenure, 1),
            "new_customer": 1 if tenure < 6 else 0,
            "high_monthly_charge": 1 if monthly_charges > 80 else 0,
            "num_services": num_services,
            "tenure_per_dollar": tenure / max(monthly_charges, 1),
        }])

        proba = predictor.predict_proba(row)[0]
        risk = classify_risk(proba)
        reasons = predictor.explain(row, top_n=5)[0]
        rec = recommend_action(row.iloc[0])
        rev_risk = revenue_at_risk(monthly_charges, proba)
        priority = retention_priority(proba, monthly_charges)

        st.markdown("---")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Churn Risk", f"{proba:.0%}")
            st.markdown(
                f"<span style='background-color:{risk_color(risk)};color:white;"
                f"padding:6px 14px;border-radius:6px;font-weight:bold;'>{risk.upper()} RISK</span>",
                unsafe_allow_html=True,
            )
            st.progress(min(max(proba, 0.0), 1.0))
            st.metric("Est. 12-mo Revenue at Risk", f"${rev_risk:,.0f}")
            st.metric("Retention Priority Score", f"{priority:,.1f}")

        with c2:
            st.subheader("Why this score?")
            for feat, val in reasons:
                direction = "🔺 increases risk" if val > 0 else "🔻 decreases risk"
                st.write(f"**{predictor.humanize_feature(feat)}** — {direction} ({val:+.2f})")

            st.subheader("Recommended Retention Action")
            st.info(rec)

else:
    st.title("📊 Customer Analytics Dashboard")

    summary = load_summary()
    metrics = load_metrics()
    scored = load_scored_customers()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{summary['total_customers']:,}")
    c2.metric("Overall Churn Rate", f"{summary['overall_churn_rate']:.1%}")
    c3.metric("High-Risk Customers", f"{summary['high_risk_customers']:,}")
    c4.metric("12-mo Revenue at Risk", f"${summary['total_revenue_at_risk_12mo']:,.0f}")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Churn by Contract Type")
        contract_churn = scored.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
        st.bar_chart(contract_churn)

        st.subheader("Risk Tier Distribution")
        risk_counts = scored["risk_level"].value_counts().reindex(["High", "Medium", "Low"])
        st.bar_chart(risk_counts)

    with col_b:
        st.subheader("Model Performance")
        st.write(f"**Best model:** {metrics['model']}")
        m = metrics["metrics"]
        st.write(
            f"- Accuracy: **{m['accuracy']:.1%}**\n"
            f"- Precision: **{m['precision']:.1%}**\n"
            f"- Recall: **{m['recall']:.1%}**\n"
            f"- F1 Score: **{m['f1']:.1%}**\n"
            f"- ROC-AUC: **{m['roc_auc']:.1%}**"
        )
        st.image(os.path.join(os.path.dirname(__file__), "..", "assets", "feature_importance.png"))

    st.markdown("---")
    st.subheader("Top Retention Priorities")
    top_priority = scored.sort_values("retention_priority", ascending=False).head(20)
    st.dataframe(
        top_priority[[
            "customerID", "churn_probability", "risk_level", "MonthlyCharges",
            "revenue_at_risk_12mo", "retention_priority", "main_reasons", "recommended_action"
        ]].rename(columns={
            "churn_probability": "Churn Risk",
            "risk_level": "Tier",
            "MonthlyCharges": "Monthly $",
            "revenue_at_risk_12mo": "Revenue at Risk",
            "retention_priority": "Priority Score",
            "main_reasons": "Main Reasons",
            "recommended_action": "Recommendation",
        }),
        use_container_width=True,
        hide_index=True,
    )
