
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details to predict the estimated "
    "chance of survival."
)

# Load saved model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

# Check model file
if not os.path.exists("model.joblib"):
    st.error("Model file is missing. Please upload model.joblib.")
    st.stop()

model = load_model()

# Passenger inputs
st.subheader("Passenger Details")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Sex",
    ["Female", "Male"]
)

age = st.slider(
    "Age",
    1, 80, 30
)

fare = st.slider(
    "Fare Paid",
    0.0, 500.0, 30.0
)

# Prediction
if st.button("Predict Survival", type="primary"):

    try:
        sex_value = 1 if sex == "Female" else 0

        passenger = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        prediction = model.predict(passenger)[0]

        probability = model.predict_proba(passenger)[0][1]

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.2%}"
        )

        if prediction == 1:
            st.success("The model predicts: Survived")
        else:
            st.warning("The model predicts: Did Not Survive")

    except Exception as e:
        st.error("Unable to make prediction. Please check the inputs.")

st.divider()

st.caption(
    "Educational project using the historical Titanic dataset. "
    "Predictions are estimates, not historical certainty."
)
