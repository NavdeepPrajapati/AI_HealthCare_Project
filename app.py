import streamlit as st
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import os

# Load shared preprocessing artifacts
scaler = joblib.load("models/scaler.joblib")
imputer = joblib.load("models/imputer.joblib")

# Load all models if available
models = {}
if os.path.exists("models/logistic_regression.joblib"):
    models["Logistic Regression"] = joblib.load("models/logistic_regression.joblib")
if os.path.exists("models/decision_tree.joblib"):
    models["Decision Tree"] = joblib.load("models/decision_tree.joblib")
if os.path.exists("models/random_forest.joblib"):
    models["Random Forest"] = joblib.load("models/random_forest.joblib")
if os.path.exists("models/keras_nn.h5"):
    models["Neural Network"] = tf.keras.models.load_model("models/keras_nn.h5")

st.title("AI Diagnostic Demo — Diabetes Risk Prediction")

st.markdown("Enter patient data and choose which AI model to use:")

# Select model
model_choice = st.selectbox("Select Model", list(models.keys()))

# User input widgets
preg = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
bp = st.number_input("BloodPressure", min_value=0, max_value=200, value=70)
skin = st.number_input("SkinThickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin", min_value=0.0, max_value=1000.0, value=79.0, format="%.1f")
bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=5.0, value=0.5, format="%.3f")
age = st.number_input("Age", min_value=0, max_value=120, value=30)

if st.button("Predict"):
    # Make dataframe from inputs
    sample = {
        "Pregnancies": preg,
        "Glucose": glucose,
        "BloodPressure": bp,
        "SkinThickness": skin,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }

    df = pd.DataFrame([sample])
    cols_with_zeros = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)
    df[cols_with_zeros] = imputer.transform(df[cols_with_zeros])
    Xs = scaler.transform(df)

    selected_model = models[model_choice]

    # Compute probability based on model type
    if model_choice == "Neural Network":
        prob = selected_model.predict(Xs).ravel()[0]
    else:
        prob = selected_model.predict_proba(Xs)[:, 1][0]

    label = int(prob >= 0.5)
    st.subheader(f"Model: {model_choice}")
    st.write(f"Predicted probability of diabetes: **{prob:.3f}**")
    st.write("Prediction:", "🔴 High Risk" if label == 1 else "🟢 Low Risk")
    st.caption("This is a demonstration model trained on a public dataset (not for clinical use).")
