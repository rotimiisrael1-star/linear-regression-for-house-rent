import streamlit as st
import joblib
import numpy as np

# Load the model (do this only once, outside any button)
try:
    model = joblib.load("house_rent_model.pkl")
except FileNotFoundError:
    st.error("Model file 'house_rent_model.pkl' not found in the current folder!")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ────────────────────────────────────────────────
st.title("House Rent Prediction System")
st.write("Enter house details to predict rent")

# Input fields
bedrooms   = st.number_input("Number of Bedrooms",   min_value=1,   step=1,   value=2)
bathrooms  = st.number_input("Number of Bathrooms",  min_value=1,   step=1,   value=2)
size       = st.number_input("House Size (sqft)",     min_value=100, step=10,  value=1000)

# Predict button
if st.button("Predict Rent"):
    # Create feature array (must match exactly what the model was trained on)
    features = np.array([[bedrooms, bathrooms, size]])
    
    try:
        prediction = model.predict(features)
        # Format nicely (assuming prediction is in your currency unit)
        predicted_rent = prediction[0]
        st.success(f"Predicted Rent: **₦{predicted_rent:,.0f}** per year")
        # Alternative formats you might want:
        # st.success(f"Predicted Rent: **₦{predicted_rent:,.2f}**")
        # st.info(f"Estimated monthly rent: **₦{predicted_rent/12:,.0f}**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
