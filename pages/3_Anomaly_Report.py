import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="Anomaly Report",
    page_icon="🚨",
    layout="wide"
)

st.title("🚨 Sales Anomaly Report")

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/Superstore.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    return df

df = load_data()

# -----------------------------
# Weekly Sales
# -----------------------------
weekly_sales = (
    df.groupby(pd.Grouper(key="Order Date", freq="W"))["Sales"]
      .sum()
      .reset_index()
)

# -----------------------------
# Isolation Forest
# -----------------------------
iso = IsolationForest(
    contamination=0.05,
    random_state=42
)

weekly_sales["Anomaly"] = iso.fit_predict(
    weekly_sales[["Sales"]]
)

anomalies = weekly_sales[weekly_sales["Anomaly"] == -1]

# -----------------------------
# Plot
# -----------------------------
fig = px.line(
    weekly_sales,
    x="Order Date",
    y="Sales",
    title="Weekly Sales with Detected Anomalies"
)

fig.add_scatter(
    x=anomalies["Order Date"],
    y=anomalies["Sales"],
    mode="markers",
    marker=dict(size=10, color="red"),
    name="Anomalies"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Summary
# -----------------------------
st.metric(
    "Number of Anomalies Detected",
    len(anomalies)
)

# -----------------------------
# Table
# -----------------------------
st.subheader("Detected Anomalies")

display = anomalies[["Order Date", "Sales"]].copy()
display.columns = ["Date", "Sales"]

st.dataframe(display, use_container_width=True)

# -----------------------------
# Interpretation
# -----------------------------
st.subheader("Interpretation")

st.markdown("""
Possible reasons for anomalies include:

- 🎉 Festival or holiday season promotions
- 💰 Large corporate or bulk orders
- 📉 Seasonal decline in demand
- 🚚 Supply chain disruptions
- 🛍️ End-of-year clearance sales

These points represent unusually high or low sales compared with the normal weekly sales pattern identified by the Isolation Forest algorithm.
""")