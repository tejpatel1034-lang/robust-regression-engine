from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.title("House Price Predictor")
model = joblib.load(Path(__file__).resolve().parents[1] / "models" / "best_regression_model.pkl")

row = {
    "area_sqft": st.number_input("Area (sq ft)", 500, 3800, 1700),
    "bedrooms": st.slider("Bedrooms", 1, 7, 3),
    "bathrooms": st.slider("Bathrooms", 1, 6, 3),
    "location_score": st.slider("Location score", 1.0, 10.0, 6.5),
    "property_age": st.slider("Property age (years)", 1, 80, 20),
    "distance_city_km": st.number_input("Distance from city (km)", 1.0, 40.0, 13.0),
    "near_school": int(st.checkbox("Near school")),
    "near_metro": int(st.checkbox("Near metro")),
    "crime_rate_index": st.slider("Crime rate index", 0.5, 12.0, 4.2),
    "sale_year": st.slider("Sale year", 2010, 2023, 2023),
    "sale_month": st.slider("Sale month", 1, 12, 6),
}

if st.button("Predict price"):
    price = model.predict(pd.DataFrame([row]))[0]
    st.success(f"Estimated price: ₹{price:,.0f}")
