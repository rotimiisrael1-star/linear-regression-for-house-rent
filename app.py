import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load model
model = joblib.load("house_rent_model.pkl")

# Title
st.title("House Rent Prediction System")
st.write("Enter house details to predict rent")

# Inputs
bedrooms = st.number_input("Number of Bedrooms", min_value=0)
bathrooms = st.number_input("Number of Bathrooms", min_value=0)
location = st.text_input("Area of interest")

size = st.number_input("House Size (sqft)", min_value=0)


# Predict Button
if st.button("Predict Rent"):

    try:
        # Create feature array
        features = np.array([[bedrooms, bathrooms, size]])

        # Make prediction
        prediction = model.predict(features)

        # Display result
        st.success(f"Predicted Rent is ₦{prediction[0]:,.2f}")
        st.balloons()

    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")

