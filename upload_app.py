import streamlit as st
import pandas as pd

st.set_page_config(page_title="Data Upload", page_icon="📁")
st.title("📁 Dataset Upload")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"Loaded `{uploaded_file.name}` with {len(df)} rows and {len(df.columns)} columns")
    st.dataframe(df)
    st.write("**Columns:**", list(df.columns))
