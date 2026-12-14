"""Part A GUI tab: vehicle selling price regression (loads saved models only)."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from numerical.preprocessing import prepare_features

PROJECT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT / "models" / "numerical"


@st.cache_resource
def load_assets():
    assets = {
        "preprocessor": joblib.load(MODEL_DIR / "preprocessor.pkl"),
        "linear": joblib.load(MODEL_DIR / "linear_regression.pkl"),
        "knn": joblib.load(MODEL_DIR / "knn_regressor.pkl"),
    }
    with open(MODEL_DIR / "config.json") as handle:
        assets["config"] = json.load(handle)
    with open(MODEL_DIR / "model_info.json") as handle:
        assets["info"] = json.load(handle)
    return assets


def render():
    st.header("Part A - Vehicle selling price prediction")
    st.caption("Saved preprocessor and regressors are loaded from models/numerical/.")
    assets = load_assets()

    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Car name / model", "Maruti Swift Dzire VDI")
        year = st.number_input("Year of purchase", 2000, 2023, 2014)
        km_driven = st.number_input("Kilometres driven", 0, 1_000_000, 145500)
        fuel = st.selectbox("Fuel", ["Diesel", "Petrol", "CNG", "LPG"])
        seller_type = st.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])
    with col2:
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
        owner = st.selectbox("Owner", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
        mileage = st.text_input("Mileage (e.g. 23.4 kmpl)", "23.4 kmpl")
        engine = st.text_input("Engine (e.g. 1248 CC)", "1248 CC")
        max_power = st.text_input("Max power (e.g. 74 bhp)", "74 bhp")
        torque = st.text_input("Torque (e.g. 190Nm@ 2000rpm)", "190Nm@ 2000rpm")
        seats = st.number_input("Seats", 2, 10, 5)

    if st.button("Predict price", type="primary"):
        raw = pd.DataFrame([{
            "name": name, "year": year, "km_driven": km_driven,
            "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
            "owner": owner, "mileage": mileage, "engine": engine,
            "max_power": max_power, "torque": torque, "seats": seats,
        }])
        cars = prepare_features(raw)
        X = assets["preprocessor"].transform(cars)
        a, b = st.columns(2)
        a.metric("Linear Regression", f"INR {float(assets['linear'].predict(X)[0]):,.0f}")
        b.metric("KNN Regressor", f"INR {float(assets['knn'].predict(X)[0]):,.0f}")
        st.caption(
            f"KNN tuned on validation: k={assets['info']['best_k']}, "
            f"weights={assets['info']['knn_weights']}."
        )
    else:
        st.info("Fill in the car details and press Predict price.")


if __name__ == "__main__":
    render()
