import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

def load_data():
    data_path = os.path.join("data", "raw", "train.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"File not found: {data_path}")
    
    df = pd.read_csv(data_path)
    return df

def preprocess_data(df):
    # Drop rows with missing target
    df = df.dropna(subset=["SalePrice"])

    # Replace missing values with median
    df = df.fillna(df.median(numeric_only=True))

    # Select numerical columns only
    df = df.select_dtypes(include=[np.number])

    X = df.drop("SalePrice", axis=1)
    y = df["SalePrice"]
    return X, y

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"RMSE: {rmse:.2f}")

    return model, rmse, X

def main():
    print("Loading data...")
    df = load_data()

    print("Preprocessing data...")
    X, y = preprocess_data(df)

    print("Training model...")
    model, rmse, X_full = train_model(X, y)

    print("Saving model...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/xgb_model.pkl")
    print("Model saved at models/xgb_model.pkl")

    # Save feature columns here INSIDE main()
    joblib.dump(X_full.columns.tolist(), "models/feature_columns.pkl")
    print("Feature columns saved at models/feature_columns.pkl")

    print("Training complete!")

if __name__ == "__main__":
    main()
