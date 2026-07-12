import streamlit as st
import pandas as pd
import plotly.express as px

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Sales Overview",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Overview Dashboard")
st.markdown("Explore Superstore sales using interactive filters and visualizations.")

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
# Sidebar Filters
# -----------------------------
st.sidebar.header("🔎 Filters")

regions = st.sidebar.multiselect(
    "Select Region",
    options=sorted(df["Region"].unique()),
    default=sorted(df["Region"].unique())
)

categories = st.sidebar.multiselect(
    "Select Category",
    options=sorted(df["Category"].unique()),
    default=sorted(df["Category"].unique())
)

filtered_df = df[
    (df["Region"].isin(regions)) &
    (df["Category"].isin(categories))
]

# -----------------------------
# KPI Cards
# -----------------------------
total_sales = filtered_df["Sales"].sum()
total_orders = filtered_df["Order ID"].nunique()
total_customers = filtered_df["Customer ID"].nunique()
avg_order_value = filtered_df["Sales"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("💰 Total Sales", f"${total_sales:,.2f}")
col2.metric("🛒 Total Orders", total_orders)
col3.metric("👥 Total Customers", total_customers)
col4.metric("📦 Avg Order Value", f"${avg_order_value:,.2f}")

st.divider()

# -----------------------------
# Total Sales by Year
# -----------------------------
yearly_sales = (
    filtered_df
    .groupby(filtered_df["Order Date"].dt.year)["Sales"]
    .sum()
    .reset_index()
)

yearly_sales.columns = ["Year", "Sales"]

fig1 = px.bar(
    yearly_sales,
    x="Year",
    y="Sales",
    color="Sales",
    text_auto=".2s",
    title="Total Sales by Year"
)

st.plotly_chart(fig1, use_container_width=True)

# -----------------------------
# Monthly Sales Trend
# -----------------------------
monthly_sales = (
    filtered_df
    .groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"]
    .sum()
    .reset_index()
)

fig2 = px.line(
    monthly_sales,
    x="Order Date",
    y="Sales",
    markers=True,
    title="Monthly Sales Trend"
)

st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# Sales by Region
# -----------------------------
col5, col6 = st.columns(2)

with col5:
    region_sales = (
        filtered_df
        .groupby("Region")["Sales"]
        .sum()
        .reset_index()
    )

    fig3 = px.pie(
        region_sales,
        values="Sales",
        names="Region",
        hole=0.4,
        title="Sales by Region"
    )

    st.plotly_chart(fig3, use_container_width=True)

# -----------------------------
# Sales by Category
# -----------------------------
with col6:
    category_sales = (
        filtered_df
        .groupby("Category")["Sales"]
        .sum()
        .reset_index()
    )

    fig4 = px.bar(
        category_sales,
        x="Category",
        y="Sales",
        color="Category",
        text_auto=".2s",
        title="Sales by Category"
    )

    st.plotly_chart(fig4, use_container_width=True)

# -----------------------------
# Top 10 Sub-Categories
# -----------------------------
top_subcategories = (
    filtered_df
    .groupby("Sub-Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig5 = px.bar(
    top_subcategories,
    x="Sales",
    y="Sub-Category",
    orientation="h",
    color="Sales",
    text_auto=".2s",
    title="Top 10 Sub-Categories by Sales"
)

st.plotly_chart(fig5, use_container_width=True)

# -----------------------------
# Filtered Dataset
# -----------------------------
st.subheader("📋 Filtered Dataset")

st.dataframe(filtered_df, use_container_width=True)