
import streamlit as st
import pandas as pd
import joblib

# Load saved model and metadata
model = joblib.load("model.pkl")
metadata = joblib.load("metadata.pkl")

columns = metadata["columns"]
numeric = metadata["numeric"]
categorical = metadata["categorical"]
defaults = metadata["defaults"]

# Website title
st.title("Used Car Price Prediction System")

st.write(
    "Enter your car details below to estimate its selling price."
)

st.subheader("Enter Car Information")

# Create input fields
input_data = {}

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
        # Convert input into DataFrame
        input_df = pd.DataFrame(
            [input_data],
            columns=columns
        )

        # Predict price
        prediction = model.predict(input_df)[0]

        # Display result
        st.success(
            f"Estimated Car Price: ${prediction:,.2f}"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
