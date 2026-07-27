# ===============================
# Language Detection App
# ===============================

import streamlit as st
import joblib

# -------------------------------
# Load Model and Vectorizer
# -------------------------------

model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Language Detection",
    page_icon="🌍",
    layout="centered"
)

# -------------------------------
# Title
# -------------------------------

st.title("🌍 Language Detection System")

st.write("Detect the language of any text using Machine Learning.")

st.divider()

# -------------------------------
# User Input
# -------------------------------

user_text = st.text_area(
    "Enter Text",
    height=180,
    placeholder="Type something here..."
)

# -------------------------------
# Prediction
# -------------------------------

if st.button("🔍 Detect Language"):

    if user_text.strip() == "":
        st.warning("Please enter some text.")

    else:

        text_vector = vectorizer.transform([user_text])

        prediction = model.predict(text_vector)

        st.success(f"Detected Language: **{prediction[0]}**")