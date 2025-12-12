from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI()

# Load model
model_path = os.path.join("models", "xgb_model.pkl")
feature_path = os.path.join("models", "feature_columns.pkl")

model = joblib.load(model_path)
feature_columns = joblib.load(feature_path)


class HouseInput(BaseModel):
    OverallQual: float
    GrLivArea: float
    GarageCars: float
    FullBath: float
    TotalBsmtSF: float


@app.post("/predict")
def predict_price(data: HouseInput):

    # Convert input to array
    incoming = {
        "OverallQual": data.OverallQual,
        "GrLivArea": data.GrLivArea,
        "GarageCars": data.GarageCars,
        "FullBath": data.FullBath,
        "TotalBsmtSF": data.TotalBsmtSF,
    }

    # Order according to training
    final_input = []

    for col in feature_columns:
        final_input.append(incoming.get(col, 0))

    final_input = np.array(final_input).reshape(1, -1)

    prediction = model.predict(final_input)[0]

    return {"predicted_price": float(prediction)}
