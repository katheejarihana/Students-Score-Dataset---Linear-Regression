import streamlit as st
import joblib

model = joblib.load("model/model.pkl")

st.title("Student Score Predictor")

hours = st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

if st.button("Predict"):
    score = model.predict([[hours]])
    st.success(f"Predicted Score: {score[0]:.2f}")