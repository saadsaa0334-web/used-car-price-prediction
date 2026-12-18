
import os
import streamlit as st
import pandas as pd
import joblib
import gdown

# Google Drive model details
MODEL_FILE = "model.pkl"
FILE_ID = "1gW2mXU9kugzjpb9jVcv738i0NvJBfURm"

# Download model if it does not exist
if not os.path.exists(MODEL_FILE):
    url = f"https://drive.google.com/uc?id={FILE_ID}"
    gdown.download(url, MODEL_FILE, quiet=False)

# Load saved model and metadata
model = joblib.load(MODEL_FILE)
metadata = joblib.load("metadata.pkl")

columns = metadata["columns"]
numeric = metadata["numeric"]
categorical = metadata["categorical"]
defaults = metadata["defaults"]

# App title
st.title("Used Car Price Prediction System")
st.write("Enter your car details to estimate its selling price.")

st.subheader("Enter Car Information")

input_data = {}

# Create input fields automatically
for col in columns:
    if col in numeric:
        input_data[col] = st.number_input(
            col,
            value=float(defaults[col])
        )
    else:
        input_data[col] = st.text_input(
            col,
            value=defaults[col]
        )

# Prediction button
if st.button("Predict Car Price"):
    try:
        input_df = pd.DataFrame([input_data], columns=columns)
        prediction = model.predict(input_df)[0]

        st.success(
            f"Estimated Car Price: ${prediction:,.2f}"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
