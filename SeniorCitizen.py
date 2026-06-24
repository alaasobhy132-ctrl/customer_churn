import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    layout="wide"
)

# ==========================
# LOAD DATA
# ==========================
@st.cache_data
def load_data():
    return pd.read_csv("telco_cleaned.csv")

df = load_data()

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("telco_churn_model.pkl")

# ==========================
# SIDEBAR
# ==========================
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go To",
    ["Dataset Information", "Data Analysis", "Prediction"]
)

# ==========================
# PAGE 1
# ==========================
if page == "Dataset Information":

    st.title("📞 Telco Customer Churn Dataset")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    st.subheader("Columns")
    st.write(df.columns.tolist())

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum())

# ==========================
# PAGE 2
# ==========================
elif page == "Data Analysis":

    st.title("📊 Exploratory Data Analysis")

    tab1, tab2 = st.tabs(["Churn Analysis", "Feature Analysis"])

    with tab1:

        fig = px.pie(
            df,
            names="Churn Value",
            title="Customer Churn Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

        fig = px.histogram(
            df,
            x="Contract",
            color="Churn Value",
            barmode="group",
            title="Contract Type vs Churn"
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:

        numerical_cols = df.select_dtypes(
            include=["int64", "float64"]
        ).columns

        selected_feature = st.selectbox(
            "Select Numerical Feature",
            numerical_cols
        )

        fig = px.histogram(
            df,
            x=selected_feature,
            color="Churn Value",
            title=f"Distribution of {selected_feature}"
        )

        st.plotly_chart(fig, use_container_width=True)

# ==========================
# PAGE 3
# ==========================
elif page == "Prediction":

    st.title("🔮 Customer Churn Prediction")

    st.sidebar.header("Customer Information")

    latitude = st.sidebar.number_input(
        "Latitude",
        value=34.0
    )

    longitude = st.sidebar.number_input(
        "Longitude",
        value=-118.0
    )

    gender = st.sidebar.selectbox(
        "Gender",
        df["Gender"].dropna().unique()
    )

    senior = st.sidebar.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.sidebar.selectbox(
        "Partner",
        df["Partner"].dropna().unique()
    )

    dependents = st.sidebar.selectbox(
        "Dependents",
        df["Dependents"].dropna().unique()
    )

    tenure = st.sidebar.number_input(
        "Tenure Months",
        min_value=0,
        max_value=100,
        value=12
    )

    phone_service = st.sidebar.selectbox(
        "Phone Service",
        df["Phone Service"].dropna().unique()
    )

    multiple_lines = st.sidebar.selectbox(
        "Multiple Lines",
        df["Multiple Lines"].dropna().unique()
    )

    internet_service = st.sidebar.selectbox(
        "Internet Service",
        df["Internet Service"].dropna().unique()
    )

    online_security = st.sidebar.selectbox(
        "Online Security",
        df["Online Security"].dropna().unique()
    )

    online_backup = st.sidebar.selectbox(
        "Online Backup",
        df["Online Backup"].dropna().unique()
    )

    device_protection = st.sidebar.selectbox(
        "Device Protection",
        df["Device Protection"].dropna().unique()
    )

    tech_support = st.sidebar.selectbox(
        "Tech Support",
        df["Tech Support"].dropna().unique()
    )

    streaming_tv = st.sidebar.selectbox(
        "Streaming TV",
        df["Streaming TV"].dropna().unique()
    )

    streaming_movies = st.sidebar.selectbox(
        "Streaming Movies",
        df["Streaming Movies"].dropna().unique()
    )

    contract = st.sidebar.selectbox(
        "Contract",
        df["Contract"].dropna().unique()
    )

    paperless = st.sidebar.selectbox(
        "Paperless Billing",
        df["Paperless Billing"].dropna().unique()
    )

    payment_method = st.sidebar.selectbox(
        "Payment Method",
        df["Payment Method"].dropna().unique()
    )

    monthly_charges = st.sidebar.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.sidebar.number_input(
        "Total Charges",
        min_value=0.0,
        value=1000.0
    )

    cltv = st.sidebar.number_input(
        "CLTV",
        min_value=0.0,
        value=3000.0
    )

    # Feature Engineering
    avg_monthly_spend = total_charges / (tenure + 1)

    services_count = sum([
        online_security == "Yes",
        online_backup == "Yes",
        device_protection == "Yes",
        tech_support == "Yes",
        streaming_tv == "Yes",
        streaming_movies == "Yes"
    ])

    loyal_customer = int(tenure >= 24)

    input_df = pd.DataFrame({

        "Latitude":[latitude],
        "Longitude":[longitude],
        "Gender":[gender],
        "Senior Citizen":[senior],
        "Partner":[partner],
        "Dependents":[dependents],
        "Tenure Months":[tenure],
        "Phone Service":[phone_service],
        "Multiple Lines":[multiple_lines],
        "Internet Service":[internet_service],
        "Online Security":[online_security],
        "Online Backup":[online_backup],
        "Device Protection":[device_protection],
        "Tech Support":[tech_support],
        "Streaming TV":[streaming_tv],
        "Streaming Movies":[streaming_movies],
        "Contract":[contract],
        "Paperless Billing":[paperless],
        "Payment Method":[payment_method],
        "Monthly Charges":[monthly_charges],
        "Total Charges":[total_charges],
        "CLTV":[cltv],
        "Avg_Monthly_Spend":[avg_monthly_spend],
        "Services_Count":[services_count],
        "Loyal_Customer":[loyal_customer]

    })

    st.subheader("Input Summary")
    st.dataframe(input_df)

    if st.button("Predict Churn"):

        prediction = model.predict(input_df)
        probability = model.predict_proba(input_df)

        if prediction[0] == 1:

            st.error(
                f"⚠️ Customer is likely to Churn\n\nProbability = {probability[0][1]:.2%}"
            )

        else:

            st.success(
                f"✅ Customer is likely to Stay\n\nProbability = {probability[0][0]:.2%}"
            )

