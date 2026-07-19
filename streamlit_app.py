import streamlit as st
import pandas as pd
import lifetimes
import numpy as np
import altair as alt
import warnings
warnings.filterwarnings("ignore")

from sklearn.cluster import KMeans
from lifetimes import ParetoNBDFitter, GammaGammaFitter

# ---------------- UI CONFIG ----------------
st.set_page_config(
    page_title="CLV Prediction",
    layout="wide",
    page_icon="📊"
)

# ---------------- HEADER ----------------
st.markdown("""
<style>
.main-title {
    font-size:40px;
    font-weight:700;
    color:#4CAF50;
}
.sub-text {
    font-size:18px;
    color:#555;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📊 Customer Lifetime Value Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Upload your RFM dataset and get insights instantly 🚀</div>', unsafe_allow_html=True)

st.markdown("---")

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Controls")

days = st.sidebar.slider("Prediction Days", 1, 365, 30)
profit = st.sidebar.slider("Profit Margin", 0.01, 0.1, 0.05)

st.sidebar.markdown("### 📄 Sample File")
st.sidebar.markdown("[Download Sample CSV](https://raw.githubusercontent.com/mukulsinghal001/customer-lifetime-prediction-using-python/main/model_deployment/sample_file.csv)")

st.sidebar.markdown("---")
st.sidebar.success("Made by Rushi ✅")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

# ---------------- MAIN FUNCTION ----------------
def process_data(data):
    df = pd.read_csv(data)
    df = df.iloc[:, 1:]

    # Pareto Model
    pareto = ParetoNBDFitter(penalizer_coef=0.1)
    pareto.fit(df["frequency"], df["recency"], df["T"])

    df["p_alive"] = pareto.conditional_probability_alive(df["frequency"], df["recency"], df["T"])
    df["predicted_purchases"] = pareto.conditional_expected_number_of_purchases_up_to_time(
        days, df["frequency"], df["recency"], df["T"]
    )

    # Clean data
    df = df[(df["frequency"] > 0) & (df["monetary_value"] > 0)]

    # Gamma-Gamma
    ggf = GammaGammaFitter(penalizer_coef=0.1)
    ggf.fit(df["frequency"], df["monetary_value"])

    df["avg_sales"] = ggf.conditional_expected_average_profit(df["frequency"], df["monetary_value"])
    df["CLV"] = ggf.customer_lifetime_value(
        pareto,
        df["frequency"],
        df["recency"],
        df["T"],
        df["monetary_value"],
        time=days
    )

    df["profit"] = df["CLV"] * profit

    # Clustering
    features = df[["predicted_purchases", "avg_sales", "CLV", "profit"]]
    kmeans = KMeans(n_clusters=4, random_state=42)
    df["Segment"] = kmeans.fit_predict(features)

    mapping = {0: "Low", 1: "High", 2: "Very High", 3: "Medium"}
    df["Segment"] = df["Segment"].map(mapping)

    return df

# ---------------- DISPLAY ----------------
if uploaded_file:

    st.success("✅ File uploaded successfully!")

    result = process_data(uploaded_file)

    st.markdown("## 📋 Prediction Results")
    st.dataframe(result, use_container_width=True)

    # Chart
    st.markdown("## 📊 Customer Segmentation")

    chart = alt.Chart(result).mark_bar().encode(
        x="Segment",
        y="count()",
        color="Segment"
    )

    st.altair_chart(chart, use_container_width=True)

    # Download button
    csv = result.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Results",
        data=csv,
        file_name="clv_results.csv",
        mime="text/csv"
    )

else:
    st.info("👆 Upload a CSV file to begin")