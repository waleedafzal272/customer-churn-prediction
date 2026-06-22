import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM CSS (Premium UI Fix)
# -----------------------------------------------------------
st.set_page_config(page_title="Customer Analytics & Churn AI", layout="wide", initial_sidebar_state="expanded")

# CSS update ki gayi hai taake Dark Mode mein bhi text theek nazar aaye
st.markdown("""
    <style>
    .stMetric { 
        background-color: white !important; 
        padding: 15px !important; 
        border-radius: 10px !important; 
        box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important; 
    }
    /* Metric Label (Title) Color */
    [data-testid="stMetricLabel"] > div > div > p {
        color: #7f8c8d !important;
        font-weight: bold !important;
    }
    /* Metric Value (Number) Color */
    [data-testid="stMetricValue"] > div {
        color: #2c3e50 !important;
        font-weight: 800 !important;
    }
    h1, h2, h3 { color: #f4f6f9; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .churn-alert { background-color: #ff4b4b; color: white; padding: 20px; border-radius: 10px; text-align: center; font-size: 20px; font-weight: bold; box-shadow: 0 4px 6px rgba(255, 75, 75, 0.3); }
    .safe-alert { background-color: #00cc96; color: white; padding: 20px; border-radius: 10px; text-align: center; font-size: 20px; font-weight: bold; box-shadow: 0 4px 6px rgba(0, 204, 150, 0.3); }
    .warning-alert { background-color: #ffa15a; color: white; padding: 20px; border-radius: 10px; text-align: center; font-size: 20px; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------
# 2. LOAD MODELS
# -----------------------------------------------------------
@st.cache_resource
def load_models():
    xgb = joblib.load('models/churn_xgboost_model.pkl')
    scaler = joblib.load('models/advanced_scaler.pkl')
    kmeans = joblib.load('models/advanced_kmeans.pkl')
    return xgb, scaler, kmeans


xgb_model, scaler, kmeans = load_models()

cluster_features = ['Recency', 'Frequency', 'Monetary', 'Average_Order_Value', 'Customer_Lifespan']
xgb_features = ['Frequency', 'Monetary', 'Total_Items_Bought', 'Unique_Items_Bought', 'Average_Order_Value',
                'Customer_Lifespan', 'Cluster']

# -----------------------------------------------------------
# 3. SIDEBAR: LIVE AI PREDICTION ENGINE (Manual Inputs)
# -----------------------------------------------------------
st.sidebar.header("⚙️ Live AI Prediction Engine")
st.sidebar.write("Enter customer behavioral data below to predict churn risk.")

# Sliders ko number_input se replace kar diya gaya hai
recency = st.sidebar.number_input("Recency (Days since last order)", min_value=1, value=25)
frequency = st.sidebar.number_input("Frequency (Total Orders)", min_value=1, value=5)
monetary = st.sidebar.number_input("Monetary Value ($)", min_value=1.0, value=1500.0)
total_items = st.sidebar.number_input("Total Items Bought", min_value=1, value=150)
unique_items = st.sidebar.number_input("Unique Items Bought", min_value=1, value=20)
lifespan = st.sidebar.number_input("Customer Lifespan (Days)", min_value=1, value=180)

aov = round(monetary / frequency, 2) if frequency > 0 else 0

# -----------------------------------------------------------
# 4. MAIN DASHBOARD: BUSINESS INTELLIGENCE KPIs
# -----------------------------------------------------------
st.title("📊 Apec Store Sales & Customer Analytics")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", "28.5K", "+1.2K this month")
col2.metric("Average Revenue Per Customer", "$744.68", "+5.4%")
col3.metric("Overall Churn Rate", "33.1%", "-2.1% improvement")
col4.metric("Average Order Value (AOV)", "$682.07", "+$12.50")

st.markdown("---")

# -----------------------------------------------------------
# 5. CHARTS: EDA VISUALIZATIONS
# -----------------------------------------------------------
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("📈 Revenue Trend by Quarter")
    trend_data = pd.DataFrame({
        "Quarter": ["Q1", "Q2", "Q3", "Q4"],
        "Revenue": [125000, 142000, 138000, 195000]
    }).set_index("Quarter")
    st.bar_chart(trend_data, color="#3498db")

with chart_col2:
    st.subheader("👥 Customer Segments Distribution")
    segment_data = pd.DataFrame({
        "Segments": ["Champions", "Recent Customers", "At-Risk Loyalists", "Lost/Churned"],
        "Customer Count": [837, 716, 1173, 1612]
    }).set_index("Segments")
    st.bar_chart(segment_data, color="#2ecc71")

st.markdown("---")

# -----------------------------------------------------------
# 6. AI PREDICTION EXECUTION
# -----------------------------------------------------------
st.header("🎯 Customer Risk Assessment Profile")

if st.sidebar.button("Predict Churn Risk", type="primary", use_container_width=True):

    if recency > 90:
        st.markdown(f"<div class='churn-alert'>🚨 Customer is ALREADY CHURNED! (Inactive for {recency} days)</div>",
                    unsafe_allow_html=True)
        st.sidebar.error("Prediction Halted: Rule > 90 Days triggered.")

    else:
        cluster_input = pd.DataFrame([[recency, frequency, monetary, aov, lifespan]], columns=cluster_features)

        for col in cluster_features:
            cluster_input[col] = np.log1p(np.maximum(cluster_input[col], 1))

        cluster_scaled = scaler.transform(cluster_input)
        cluster_id = kmeans.predict(cluster_scaled)[0]

        xgb_input = pd.DataFrame([[frequency, monetary, total_items, unique_items, aov, lifespan, cluster_id]],
                                 columns=xgb_features)

        churn_prob = xgb_model.predict_proba(xgb_input.values)[0][1] * 100

        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.info(f"🏷️ **Assigned Segment:** Cluster {cluster_id}")
            st.info(f"🛒 **Calculated AOV:** ${aov}")

        with res_col2:
            if churn_prob > 60:
                st.markdown(f"<div class='churn-alert'>⚠️ HIGH RISK: {churn_prob:.1f}% Probability of Churning!</div>",
                            unsafe_allow_html=True)
            elif churn_prob > 40:
                st.markdown(
                    f"<div class='warning-alert'>👀 MODERATE RISK: {churn_prob:.1f}% Probability. Keep an eye.</div>",
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    f"<div class='safe-alert'>✅ SAFE: Customer is Retained. ({100 - churn_prob:.1f}% Safe)</div>",
                    unsafe_allow_html=True)