
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title='Customer Churn Prediction',
    layout='wide'
)

st.title("📞 Customer Churn Prediction")

# Load data
df = pd.read_csv('telco_cleaned.csv')

# Load model
model = joblib.load('telco_churn_model.pkl')
