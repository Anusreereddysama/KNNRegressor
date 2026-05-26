import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page configuration
st.set_page_config(page_title="KNN Regressor")

st.title("🏠 House Price Prediction using KNN Regressor")

st.write("Enter housing details below:")

# Input fields
MedInc = st.number_input("Median Income", 0.0, 20.0)
HouseAge = st.number_input("House Age", 0.0, 100.0)
AveRooms = st.number_input("Average Rooms", 0.0, 20.0)
AveBedrms = st.number_input("Average Bedrooms", 0.0, 10.0)
Population = st.number_input("Population", 0.0, 50000.0)
AveOccup = st.number_input("Average Occupancy", 0.0, 20.0)
Latitude = st.number_input("Latitude", 30.0, 50.0)
Longitude = st.number_input("Longitude", -130.0, -100.0)

# Prediction button
if st.button("Predict House Price"):

    input_data = np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])

    # Scale data
    scaled_data = scaler.transform(input_data)

    # Predict
    prediction = model.predict(scaled_data)

    st.success(f"🏡 Predicted House Price: ${prediction[0]*100000:.2f}")