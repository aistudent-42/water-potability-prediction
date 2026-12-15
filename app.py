import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Water Potability Checker", page_icon="💧")

model = joblib.load("water_model.pkl")

st.title("💧 Water Potability Prediction System")
st.write("Machine Learning Based Water Quality Prediction")
st.info("Enter water quality parameters to predict water potability.")

st.subheader("Water Quality Parameters")

col1, col2 = st.columns(2)

with col1:
    ph = st.number_input("pH", 0.0, 14.0, 7.0, key="ph")
    hardness = st.number_input("Hardness", min_value=0.0, value=196.0, key="hardness")
    solids = st.number_input("Solids", min_value=0.0, value=22000.0, key="solids")
    chloramines = st.number_input("Chloramines", min_value=0.0, value=7.0, key="chloramines")
    sulfate = st.number_input("Sulfate", min_value=0.0, value=333.0, key="sulfate")

with col2:
    conductivity = st.number_input("Conductivity", min_value=0.0, value=426.0, key="conductivity")
    organic_carbon = st.number_input("Organic Carbon", min_value=0.0, value=14.0, key="organic_carbon")
    trihalomethanes = st.number_input("Trihalomethanes", min_value=0.0, value=66.0, key="trihalomethanes")
    turbidity = st.number_input("Turbidity", min_value=0.0, value=3.9, key="turbidity")

if st.button("Check Water Quality", key="predict_button"):
    input_data = pd.DataFrame([{
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("💧 POTABLE - Model predicts this water is potable.")
    else:
        st.error("⚠️ NOT POTABLE - Model predicts this water is not potable.")

st.caption("Note: This prediction does not replace laboratory water testing.")
