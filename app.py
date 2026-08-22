import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="SmartCart Clustering",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 SmartCart Customer Segmentation")
st.write("AI-powered customer clustering using K-Means")

# Load dataset
df = pd.read_csv("smartcart_customers.csv")

# -----------------------------
# Same preprocessing as notebook
# -----------------------------

df["Income"] = df["Income"].fillna(df["Income"].median())

df["Age"] = 2026 - df["Year_Birth"]

df["Dt_Customer"] = pd.to_datetime(
    df["Dt_Customer"], dayfirst=True
)

reference_date = df["Dt_Customer"].max()

df["Cutomer_Tenure_Days"] = (
    reference_date - df["Dt_Customer"]
).dt.days

df["Total_spending"] = (
    df["MntWines"]
    + df["MntFruits"]
    + df["MntMeatProducts"]
    + df["MntFishProducts"]
    + df["MntSweetProducts"]
    + df["MntGoldProds"]
)

df["Total_Children"] = df["Kidhome"] + df["Teenhome"]

df["Education"] = df["Education"].replace({
    "Basic": "Undergraduate",
    "2n Cycle": "Undergraduate",
    "Graduation": "Graduate",
    "PhD": "Postgraduate",
    "Master": "Postgraduate"
})

df["Living_With"] = df["Marital_Status"].replace({
    "Married": "Partner",
    "Together": "Partner",
    "Single": "Alone",
    "Divorced": "Alone",
    "Alone": "Alone",
    "Widow": "Alone",
    "YOLO": "Alone",
    "Absurd": "Alone"
})

cols = [
    "ID", "Year_Birth", "Marital_Status",
    "Kidhome", "Teenhome", "Dt_Customer"
]

spending_cols = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds"
]

df_cleaned = df.drop(
    columns=cols + spending_cols
)

df_cleaned = df_cleaned[df_cleaned["Age"] < 90]
df_cleaned = df_cleaned[df_cleaned["Income"] < 600_000]

# Encoding
cat_cols = ["Education", "Living_With"]

ohe = OneHotEncoder(handle_unknown="ignore")

encoded = ohe.fit_transform(
    df_cleaned[cat_cols]
)

encoded_df = pd.DataFrame(
    encoded.toarray(),
    columns=ohe.get_feature_names_out(cat_cols),
    index=df_cleaned.index
)

X = pd.concat(
    [
        df_cleaned.drop(columns=cat_cols),
        encoded_df
    ],
    axis=1
)

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

# K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X_pca)

df_cleaned["Cluster"] = labels

# -----------------------------
# Dashboard
# -----------------------------

st.subheader("📊 Customer Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", len(df))
col2.metric("Clusters", "4")
col3.metric("Algorithm", "K-Means")

# Cluster distribution
st.subheader("Customer Cluster Distribution")

cluster_counts = df_cleaned["Cluster"].value_counts().sort_index()

fig = px.bar(
    x=cluster_counts.index,
    y=cluster_counts.values,
    labels={
        "x": "Cluster",
        "y": "Customers"
    }
)

st.plotly_chart(fig, use_container_width=True)

# PCA visualization
st.subheader("3D Customer Clusters")

plot_df = pd.DataFrame({
    "PCA1": X_pca[:, 0],
    "PCA2": X_pca[:, 1],
    "PCA3": X_pca[:, 2],
    "Cluster": labels.astype(str)
})

fig3d = px.scatter_3d(
    plot_df,
    x="PCA1",
    y="PCA2",
    z="PCA3",
    color="Cluster",
    title="SmartCart Customer Segments"
)

st.plotly_chart(fig3d, use_container_width=True)

# -----------------------------
# Cluster Summary
# -----------------------------

st.subheader("📈 Cluster Characteristics")

summary = df_cleaned.copy()

summary["Cluster"] = labels

summary_table = summary.groupby("Cluster")[
    [
        "Income",
        "Recency",
        "NumDealsPurchases",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
        "NumWebVisitsMonth",
        "Total_spending",
        "Age"
    ]
].mean().round(2)

st.dataframe(
    summary_table,
    use_container_width=True
)

# -----------------------------
# New Customer Prediction
# -----------------------------

st.header("🎯 Predict New Customer Cluster")

st.write(
    "Enter customer information below to predict the customer's segment."
)

col1, col2 = st.columns(2)

with col1:
    income = st.number_input(
        "Income",
        min_value=0,
        value=70000
    )

    recency = st.number_input(
        "Recency",
        min_value=0,
        value=20
    )

    deals = st.number_input(
        "Deal Purchases",
        min_value=0,
        value=2
    )

    web_purchases = st.number_input(
        "Web Purchases",
        min_value=0,
        value=5
    )

    catalog_purchases = st.number_input(
        "Catalog Purchases",
        min_value=0,
        value=3
    )

with col2:
    store_purchases = st.number_input(
        "Store Purchases",
        min_value=0,
        value=5
    )

    web_visits = st.number_input(
        "Web Visits / Month",
        min_value=0,
        value=5
    )

    total_spending = st.number_input(
        "Total Spending",
        min_value=0,
        value=500
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=40
    )

    total_children = st.number_input(
        "Total Children",
        min_value=0,
        value=1
    )

education = st.selectbox(
    "Education",
    ["Undergraduate", "Graduate", "Postgraduate"]
)

living_with = st.selectbox(
    "Living With",
    ["Alone", "Partner"]
)

if st.button("🔮 Predict Customer Cluster"):

    # Create new customer
    new_customer = pd.DataFrame([{
        "Income": income,
        "Recency": recency,
        "NumDealsPurchases": deals,
        "NumWebPurchases": web_purchases,
        "NumCatalogPurchases": catalog_purchases,
        "NumStorePurchases": store_purchases,
        "NumWebVisitsMonth": web_visits,
        "Response": 0,
        "Age": age,
        "Cutomer_Tenure_Days": 365,
        "Total_spending": total_spending,
        "Total_Children": total_children,
        "Education": education,
        "Living_With": living_with,
        "Complain": 0
    }])

    # Encode categorical columns
    new_encoded = ohe.transform(
        new_customer[cat_cols]
    )

    new_encoded_df = pd.DataFrame(
        new_encoded.toarray(),
        columns=ohe.get_feature_names_out(cat_cols)
    )

    new_customer = pd.concat(
        [
            new_customer.drop(columns=cat_cols),
            new_encoded_df
        ],
        axis=1
    )

    # Make sure columns match training data
    new_customer = new_customer.reindex(
        columns=X.columns,
        fill_value=0
    )

    # Scale
    new_scaled = scaler.transform(new_customer)

    # PCA
    new_pca = pca.transform(new_scaled)

    # Predict
    prediction = kmeans.predict(new_pca)[0]

    st.success(
        f"🎯 Customer belongs to **Cluster {prediction}**"
    )

    cluster_names = {
        0: "Low / Moderate Value Customer",
        1: "High-Value Customer",
        2: "Low-Spending Customer",
        3: "High-Spending Customer"
    }

    st.info(
        f"Customer Segment: **{cluster_names[prediction]}**"
    )