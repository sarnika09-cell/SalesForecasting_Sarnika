import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Demand Segments",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Product Demand Segmentation")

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
# Feature Engineering
# -----------------------------
monthly = (
    df.groupby(["Sub-Category", pd.Grouper(key="Order Date", freq="ME")])["Sales"]
      .sum()
      .reset_index()
)

features = monthly.groupby("Sub-Category").agg(
    Total_Sales=("Sales", "sum"),
    Sales_Volatility=("Sales", "std"),
    Average_Order_Value=("Sales", "mean")
)

growth = (
    monthly.groupby("Sub-Category")["Sales"]
    .apply(lambda x: ((x.iloc[-1]-x.iloc[0])/x.iloc[0])*100 if len(x)>1 and x.iloc[0]!=0 else 0)
)

features["Growth_Rate"] = growth

features = features.fillna(0)

# -----------------------------
# Scaling
# -----------------------------
scaler = StandardScaler()

scaled = scaler.fit_transform(features)

# -----------------------------
# KMeans
# -----------------------------
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

features["Cluster"] = kmeans.fit_predict(scaled)

# -----------------------------
# PCA
# -----------------------------
pca = PCA(n_components=2)

pca_result = pca.fit_transform(scaled)

plot_df = pd.DataFrame({
    "PC1": pca_result[:,0],
    "PC2": pca_result[:,1],
    "Cluster": features["Cluster"].astype(str),
    "Sub-Category": features.index
})

# -----------------------------
# Cluster Labels
# -----------------------------
cluster_names = {
    0:"High Volume, Stable Demand",
    1:"Low Volume, High Volatility",
    2:"Growing Demand",
    3:"Declining Demand"
}

features["Segment"] = features["Cluster"].map(cluster_names)

# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(10,6))

for cluster in plot_df["Cluster"].unique():

    subset = plot_df[plot_df["Cluster"]==cluster]

    ax.scatter(
        subset["PC1"],
        subset["PC2"],
        label=f"Cluster {cluster}",
        s=100
    )

    for i,row in subset.iterrows():
        ax.text(
            row["PC1"],
            row["PC2"],
            row["Sub-Category"],
            fontsize=8
        )

ax.set_title("Product Demand Segments")
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.legend()

st.pyplot(fig)

# -----------------------------
# Cluster Table
# -----------------------------
st.subheader("Sub-Category Segments")

display = features.reset_index()

display = display[
    [
        "Sub-Category",
        "Segment"
    ]
]

st.dataframe(
    display,
    use_container_width=True
)

# -----------------------------
# Stocking Strategy
# -----------------------------
st.subheader("Recommended Stocking Strategy")

st.markdown("""

### 🟢 High Volume, Stable Demand
- Maintain high inventory levels
- Ensure continuous stock availability
- Prioritize replenishment

---

### 🟡 Growing Demand
- Increase inventory gradually
- Monitor demand regularly
- Expand supplier capacity

---

### 🔵 Low Volume, High Volatility
- Maintain limited inventory
- Replenish based on demand
- Avoid overstocking

---

### 🔴 Declining Demand
- Reduce stock levels
- Avoid excess purchasing
- Offer discounts to clear inventory

""")