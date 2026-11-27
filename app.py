
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="Rwanda Location Predictor",
    page_icon="📍",
    layout="wide"
)

# -------------------------------
# LOAD MODEL
# -------------------------------
MODEL_PATH = "model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# -------------------------------
# APPLICATION HEADER
# -------------------------------
st.title("📍 Rwanda Location Prediction System")
st.markdown(
    "### Machine Learning Powered Prediction Dashboard"
)

st.write(
    "This application uses a trained Linear Regression model "
    "to generate predictions from location dataset inputs."
)

st.divider()

# -------------------------------
# CHECK MODEL
# -------------------------------
if not os.path.exists(MODEL_PATH):
    st.error("model.joblib not found. Please place it in the application folder.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# -------------------------------
# MODEL INFORMATION
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    st.metric("Model Status", "Loaded successfully")

with col2:
    st.metric("Algorithm", "Linear Regression")

st.divider()

# -------------------------------
# PREDICTION
# -------------------------------
st.subheader("Enter Location Data")

feature_names = getattr(model, "feature_names_in_", None)

if feature_names is None:
    st.warning(
        "Your model does not expose feature names. "
        "Please provide the original training feature columns."
    )
    st.stop()

with st.form("prediction_form"):

    input_data = {}

    columns = st.columns(2)

    for i, feature in enumerate(feature_names):
        with columns[i % 2]:
            input_data[feature] = st.number_input(
                f"{feature}",
                value=0.0,
                format="%.4f"
            )

    submitted = st.form_submit_button(
        "Generate Prediction",
        use_container_width=True
    )

    if submitted:

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_names
        )

        try:
            prediction = model.predict(input_df)

            st.success("Prediction generated successfully!")

            st.subheader("Prediction Result")

            st.metric(
                label="Predicted Value",
                value=f"{prediction[0]:,.4f}"
            )

            st.write("Input Data")
            st.dataframe(input_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

st.divider()

st.caption(
    "Rwanda Location Prediction System | Machine Learning Project"
)
