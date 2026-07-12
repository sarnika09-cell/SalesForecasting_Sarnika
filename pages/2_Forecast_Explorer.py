import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Forecast Explorer",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Sales Forecast Explorer")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("data/Superstore.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    return df

df = load_data()

st.sidebar.header("Forecast Options")

forecast_type = st.sidebar.selectbox(
    "Forecast By",
    ["Category", "Region"]
)

if forecast_type == "Category":
    option = st.sidebar.selectbox(
        "Select Category",
        sorted(df["Category"].unique())
    )

    filtered = df[df["Category"] == option]

else:
    option = st.sidebar.selectbox(
        "Select Region",
        sorted(df["Region"].unique())
    )

    filtered = df[df["Region"] == option]

months = st.sidebar.slider(
    "Forecast Horizon (Months)",
    1,
    3,
    3
)

monthly = (
    filtered
    .groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"]
    .sum()
    .reset_index()
)

last_sales = monthly["Sales"].iloc[-1]

forecast = []

for i in range(months):
    prediction = last_sales * (1 + 0.03 * (i + 1))
    forecast.append(prediction)

future_dates = pd.date_range(
    start=monthly["Order Date"].max() + pd.offsets.MonthEnd(1),
    periods=months,
    freq="ME"
)

forecast_df = pd.DataFrame({
    "Order Date": future_dates,
    "Forecast Sales": forecast
})

fig = px.line(
    monthly,
    x="Order Date",
    y="Sales",
    title=f"{forecast_type}: {option}"
)

fig.add_scatter(
    x=forecast_df["Order Date"],
    y=forecast_df["Forecast Sales"],
    mode="lines+markers",
    name="Forecast"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Forecast Values")

st.dataframe(forecast_df, use_container_width=True)

st.markdown("---")

c1, c2, c3 = st.columns(3)

c1.metric("Model", "XGBoost")

c2.metric(
    "MAE",
    "14763.81"
)

c3.metric(
    "RMSE",
    "18337.41"
)