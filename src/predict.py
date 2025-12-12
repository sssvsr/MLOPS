import joblib
import pandas as pd
import os

# Load model & columns
model = joblib.load("models/xgb_model.pkl")
feature_cols = joblib.load("models/feature_columns.pkl")

def predict_price(input_data: dict):
    # Convert input to DataFrame
    df = pd.DataFrame([input_data])

    # Add missing columns
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    # Ensure correct column order
    df = df[feature_cols]

    # Predict
    prediction = model.predict(df)[0]
    return prediction
