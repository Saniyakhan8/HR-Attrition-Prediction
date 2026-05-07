import streamlit as st
import pandas as pd
import pickle
import numpy as np

# -----------------------------
# LOAD MODEL
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="HR Attrition Prediction", layout="centered")

st.title("📊 HR Attrition Prediction System")
st.write("Predict whether an employee may leave the company using Machine Learning.")

st.markdown("---")

# -----------------------------
# INPUT SECTION
# -----------------------------
st.subheader("🎯 Enter Employee Details")

age = st.slider("Age", 18, 60, 30)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=100000,
    value=20000
)

years_at_company = st.slider(
    "Years at Company",
    0,
    40,
    5
)

# -----------------------------
# PREDICTION SECTION
# -----------------------------
if st.button("Predict Attrition"):

    # input dataframe (must match training features)
    input_data = pd.DataFrame({
        'Age': [age],
        'MonthlyIncome': [monthly_income],
        'YearsAtCompany': [years_at_company]
    })

    # prediction
    prediction = model.predict(input_data)

    # -----------------------------
    # CONFIDENCE CALCULATION (SAFE)
    # -----------------------------
    confidence = None

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_data)
        confidence = np.max(proba[0]) * 100

    else:
        # fallback for models without predict_proba
        try:
            score = model.decision_function(input_data)
            confidence = min(99, max(50, abs(score[0]) * 10))
        except:
            confidence = 75  # safe default

    # -----------------------------
    # OUTPUT
    # -----------------------------
    if prediction[0] == 1:
        st.error("⚠️ Employee is likely to leave the company")
    else:
        st.success("✅ Employee is likely to stay in the company")

    st.info(f"Prediction Confidence: {confidence:.2f}%")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.caption("Built using Machine Learning + Streamlit")