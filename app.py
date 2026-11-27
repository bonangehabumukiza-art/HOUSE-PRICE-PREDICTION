
# ==========================================
# RWANDA LOCATION PREDICTION SYSTEM
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Rwanda Location Predictor",
    page_icon="📍",
    layout="wide"
)

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}
h1 {
    color: #12345a;
}
.stButton>button {
    background-color: #12345a;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.title("🇷🇼 Rwanda Location Prediction System")

st.markdown(
    "### Machine Learning Powered Prediction Dashboard"
)

st.write(
    "This application uses a trained machine learning model "
    "to generate predictions from Rwanda location dataset inputs."
)

st.divider()

# ==========================================
# CHECK JOBLIB
# ==========================================

try:
    import joblib
except ModuleNotFoundError:
    st.error(
        "The joblib package is missing. "
        "Add 'joblib' to requirements.txt in your GitHub repository "
        "and redeploy the application."
    )
    st.stop()

# ==========================================
# LOAD MODEL
# ==========================================

MODEL_PATH = "model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error(
        "model.joblib was not found. "
        "Upload it to the same folder as app.py."
    )
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# ==========================================
# MODEL INFORMATION
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Status", "Loaded")

with col2:
    st.metric("Algorithm", "Linear Regression")

with col3:
    st.metric("Prediction System", "Ready")

st.divider()

# ==========================================
# PREDICTION
# ==========================================

st.subheader("📊 Enter Location Data")

feature_names = getattr(
    model,
    "feature_names_in_",
    None
)

if feature_names is None:
    st.warning(
        "The model does not contain feature names. "
        "Please save the complete training pipeline "
        "using the original dataset columns."
    )
    st.stop()

with st.form("prediction_form"):

    input_data = {}

    columns = st.columns(2)

    for i, feature in enumerate(feature_names):

        with columns[i % 2]:

            input_data[feature] = st.number_input(
                label=str(feature),
                value=0.0,
                format="%.4f"
            )

    submitted = st.form_submit_button(
        "🚀 Generate Prediction",
        use_container_width=True
    )

# ==========================================
# PREDICTION RESULT
# ==========================================

if submitted:

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    try:

        prediction = model.predict(input_df)

        st.success("Prediction generated successfully!")

        st.subheader("🎯 Prediction Result")

        st.metric(
            label="Predicted Value",
            value=f"{prediction[0]:,.4f}"
        )

        st.subheader("Input Data")

        st.dataframe(
            input_df,
            use_container_width=True
        )

        result_df = input_df.copy()

        result_df["Predicted_Value"] = prediction

        csv = result_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction",
            data=csv,
            file_name="rwanda_location_prediction.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Rwanda Location Prediction System | "
    "Machine Learning Project"
)
