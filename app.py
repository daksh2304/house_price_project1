"""House Price Predictor - Streamlit frontend.

Run:  streamlit run app.py
Needs best_house_price_model.joblib (created by house_price_prediction.py) in the same folder.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent

# Same columns, in the same order, as the model was trained on
FEATURES = [
    "area_sqft", "bedrooms", "bathrooms", "floors", "age_years", "distance_km", "parking",
    "random_noise", "city_Mumbai", "city_Pune", "city_Rajkot", "city_Surat", "city_Vadodara",
    "furnishing_Semi-Furnished", "furnishing_Unfurnished",
]
CITIES = ["Ahmedabad", "Mumbai", "Pune", "Rajkot", "Surat", "Vadodara"]
FURNISHING = ["Unfurnished", "Semi-Furnished", "Furnished"]

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "best_house_price_model.joblib")


def to_features(areas, city, bedrooms, bathrooms, floors, age, distance, parking, furnishing):
    """Turn the form values into the exact feature table the model expects."""
    frame = pd.DataFrame({
        "city": city, "area_sqft": np.atleast_1d(areas), "bedrooms": bedrooms,
        "bathrooms": bathrooms, "floors": floors, "age_years": float(age),
        "distance_km": float(distance), "parking": int(parking), "furnishing": furnishing,
        "random_noise": 0.0,
    })
    frame = pd.get_dummies(frame, columns=["city", "furnishing"], dtype=int)
    return frame.reindex(columns=FEATURES, fill_value=0)


def format_price(lakh):
    return f"₹{lakh / 100:.2f} crore" if lakh >= 100 else f"₹{lakh:.2f} lakh"


model = load_model()

st.title("🏠 House Price Predictor")
st.caption("Polynomial Regression trained on 100,000 synthetic house records")

left, right = st.columns(2)
with left:
    city = st.selectbox("City", CITIES, index=CITIES.index("Vadodara"))
    area = st.slider("Area (sq ft)", 400, 4000, 1400, step=50)
    bedrooms = st.slider("Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
with right:
    floors = st.slider("Floors", 1, 3, 2)
    age = st.slider("Age of house (years)", 0, 40, 5)
    distance = st.slider("Distance from city centre (km)", 0.5, 40.0, 8.0, step=0.5)
    furnishing = st.selectbox("Furnishing", FURNISHING, index=1)
parking = st.checkbox("Parking available", value=True)

details = (city, bedrooms, bathrooms, floors, age, distance, parking, furnishing)
price = float(model.predict(to_features(area, *details))[0])

st.divider()
st.metric("Estimated price", format_price(price))

# How the price changes with area, keeping everything else the same
areas = np.arange(400, 4001, 100)
curve = pd.DataFrame({
    "Area (sq ft)": areas,
    "Predicted price (lakh)": model.predict(to_features(areas, *details)),
}).set_index("Area (sq ft)")
st.subheader("Price vs area for this house")
st.line_chart(curve)

with st.expander("About the model"):
    results = BASE / "model_comparison.csv"
    if results.exists():
        st.write("All models compared on the test set (lower RMSE is better):")
        st.dataframe(pd.read_csv(results)[["rank", "model", "test_rmse", "test_r2"]],
                     hide_index=True)
    st.write("The data is synthetic, so prices are for demonstration only.")
