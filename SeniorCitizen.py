import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.io as pio
import joblib

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    layout="wide"
)

# ==========================
# PLOTLY THEME
# ==========================

pio.templates.default = "plotly"

# ==========================
# CUSTOM CSS (Background + Styling)
# ==========================

st.markdown("""
<style>
/* Light Background */
.stApp {
    background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 55%, #fefce8 100%);
    color: #0f172a;
}

/* Sidebar */
section[data-testid="stSidebar"] > div:first-child {
    background: rgba(255,255,255,0.78);
    backdrop-filter: blur(10px);
    border-right: 1px solid rgba(15, 23, 42, 0.08);
}

/* Card-like look for metrics */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.9);
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 14px;
    padding: 12px;
}

/* Plotly backgrounds */
.js-plotly-plot .plotly .bg {
    fill: transparent !important;
}

/* Buttons */
button[kind="primary"] {
    background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
    border: none !important;
    color: white !important;
    font-weight: 700;
}
button[kind="secondary"] {
    background: rgba(2,6,23,0.06) !important;
    border: 1px solid rgba(2,6,23,0.12) !important;
    color: #0f172a !important;
    font-weight: 700;
}

/* soften default separators */
hr {
    border-color: rgba(15,23,42,0.08) !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================
# HERO COMPONENT
# ==========================

def hero(title, subtitle=None, emoji="📊"):
    st.markdown(f"""
    <div style="
        padding: 18px 22px;
        border-radius: 18px;
        background: rgba(255,255,255,0.75);
        border: 1px solid rgba(15, 23, 42, 0.10);
        margin-bottom: 16px;
    ">
      <h1 style="margin:0; font-size: 28px;">
        {emoji} {title}
      </h1>
      <p style="margin:8px 0 0 0; color:#475569;">
        {subtitle or ""}
      </p>
    </div>
    """, unsafe_allow_html=True)

# ==========================
# LOAD DATA
# ==========================

@st.cache_data
def load_data():
    return pd.read_csv(r"E:\telco_cleaned.csv")

df = load_data()

# ==========================
# LOAD MODEL
# ==========================

model = joblib.load(r"E:\telco_churn_model.pkl")

# ==========================
# SIDEBAR
# ==========================

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Go To",
    ["Dataset Information", "Data Analysis", "Prediction"]
)

# ==========================
# PAGE 1 - Dataset Information
# ==========================

if page == "Dataset Information":

    hero("Telco Customer Churn Dashboard", "Explore dataset details and KPIs", "📞")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.divider()

    st.subheader("Key Performance Indicators")

    col1, col2, col3, col4 = st.columns(4)

    total_customers = df.shape[0]
    churn_rate = (df["Churn Value"].mean()) * 100
    avg_monthly = df["Monthly Charges"].mean()
    avg_tenure = df["Tenure Months"].mean()

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churn Rate", f"{churn_rate:.2f}%")
    col3.metric("Average Monthly Charges", f"${avg_monthly:.2f}")
    col4.metric("Average Tenure", f"{avg_tenure:.1f} Months")

    st.divider()

    info1, info2 = st.columns(2)

    with info1:
        st.write("### Dataset Shape")
        st.write(f"Rows: {df.shape[0]}")
        st.write(f"Columns: {df.shape[1]}")

        st.write("### Missing Values")
        st.dataframe(df.isnull().sum().reset_index().rename(
            columns={"index": "Column", 0: "Missing Values"}
        ))

    with info2:
        st.write("### Data Types")
        st.dataframe(df.dtypes.reset_index().rename(
            columns={"index": "Column", 0: "Data Type"}
        ))

# ==========================
# PAGE 2 - Data Analysis
# ==========================

elif page == "Data Analysis":

    hero("Exploratory Data Analysis", "Visualize churn and features", "📊")

    tab1, tab2, tab3 = st.tabs(["Churn Analysis", "Feature Analysis", "Correlation Heatmap"])

    with tab1:
        fig = px.pie(df, names="Churn Value", title="Customer Churn Distribution")
        st.plotly_chart(fig, use_container_width=True)

        fig = px.histogram(df, x="Contract", color="Churn Value", barmode="group", title="Contract Type vs Churn")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns
        selected_feature = st.selectbox("Select Numerical Feature", numerical_cols)

        fig = px.histogram(df, x=selected_feature, color="Churn Value", title=f"Distribution of {selected_feature}")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        corr = df.select_dtypes(include=["int64", "float64"]).corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Heatmap")
        st.plotly_chart(fig, use_container_width=True)

# ==========================
# PAGE 3 - Prediction
# ==========================


elif page == "Prediction":

    hero("Customer Churn Prediction", "Enter customer info to get churn probability", "🔮")

    st.markdown("### 👤 Customer & Services Information")

    with st.form("prediction_form"):
        left, right = st.columns(2)

        with left:
            st.subheader("📍 Location & Basics")
            gender = st.selectbox("Gender", df["Gender"].dropna().unique())
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", df["Partner"].dropna().unique())
            dependents = st.selectbox("Dependents", df["Dependents"].dropna().unique())

            tenure = st.number_input("Tenure Months", min_value=0, max_value=100, value=12)

            phone_service = st.selectbox("Phone Service", df["Phone Service"].dropna().unique())
            multiple_lines = st.selectbox("Multiple Lines", df["Multiple Lines"].dropna().unique())

        with right:
            st.subheader("🌐 Internet, Streaming & Contract")
            internet_service = st.selectbox("Internet Service", df["Internet Service"].dropna().unique())
            online_security = st.selectbox("Online Security", df["Online Security"].dropna().unique())
            online_backup = st.selectbox("Online Backup", df["Online Backup"].dropna().unique())
            device_protection = st.selectbox("Device Protection", df["Device Protection"].dropna().unique())
            tech_support = st.selectbox("Tech Support", df["Tech Support"].dropna().unique())
            streaming_tv = st.selectbox("Streaming TV", df["Streaming TV"].dropna().unique())
            streaming_movies = st.selectbox("Streaming Movies", df["Streaming Movies"].dropna().unique())

            contract = st.selectbox("Contract", df["Contract"].dropna().unique())
            paperless = st.selectbox("Paperless Billing", df["Paperless Billing"].dropna().unique())
            payment_method = st.selectbox("Payment Method", df["Payment Method"].dropna().unique())

            monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0, format="%.2f")
            total_charges = st.number_input("Total Charges", min_value=0.0, value=1000.0, format="%.2f")
            cltv = st.number_input("CLTV",min_value=0.0,value=float(df["CLTV"].mean()),format="%.2f")
            avg_monthly_spend = st.number_input("Avg Monthly Spend",min_value=0.0,value=float(df["Avg_Monthly_Spend"].mean()),format="%.2f")
            services_count = st.number_input("Services Count",min_value=0,max_value=20,value=int(df["Services_Count"].mean()))

            loyal_customer = st.selectbox( "Loyal Customer", [0, 1])

            latitude = st.number_input( "Latitude", value=float(df["Latitude"].mean()), format="%.6f")

            longitude = st.number_input("Longitude",value=float(df["Longitude"].mean()),format="%.6f")



        # ✅ زرار الـ Submit
        submitted = st.form_submit_button("🔮 Predict")

    if submitted:
        st.success("✅ Form submitted! Running prediction...")

        # نبني الـ DataFrame بالأعمدة الموجودة فعلاً في الـ CSV
        input_data = pd.DataFrame({
            "Senior Citizen": [senior],
            "Tenure Months": [tenure],
            "Monthly Charges": [monthly_charges],
            "Total Charges": [total_charges],
            "Gender": [gender],
            "Partner": [partner],
            "Dependents": [dependents],
            "Phone Service": [phone_service],
            "Multiple Lines": [multiple_lines],
            "Internet Service": [internet_service],
            "Online Security": [online_security],
            "Online Backup": [online_backup],
            "Device Protection": [device_protection],
            "Tech Support": [tech_support],
            "Streaming TV": [streaming_tv],
            "Streaming Movies": [streaming_movies],
            "Contract": [contract],
            "Paperless Billing": [paperless],
            "Payment Method": [payment_method],
            "CLTV": [cltv],
            "Avg_Monthly_Spend": [avg_monthly_spend],
            "Services_Count": [services_count],
            "Loyal_Customer": [loyal_customer],
            "Latitude": [latitude],
            "Longitude": [longitude]

              })

        # ✅ التنبؤ باستخدام الموديل
        prediction = model.predict(input_data)[0]

        # ✅ عرض النتيجة
        if prediction == 1:
            st.error("⚠️ This customer is likely to CHURN.")
        else:
            st.success("🎉 This customer is NOT likely to churn.")

