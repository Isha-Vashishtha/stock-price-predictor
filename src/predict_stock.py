# src/predict_stock.py
import pandas as pd
import numpy as np
import joblib, os
from src.features import make_features

def predict_last(csv_path, model_type="Best Saved Model"):
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    feat = make_features(df)
    X = feat.drop(columns=['target_1'])
    X = X.select_dtypes(include=[np.number]).iloc[-1:].values  # last row for prediction

    scaler = joblib.load("models/scaler.joblib")
    X_scaled = scaler.transform(X)

    # Load appropriate model
    if model_type == "Linear Regression":
        model = joblib.load("models/linear_model.joblib")
    elif model_type == "XGBoost":
        model = joblib.load("models/xgb_model.joblib")
    else:
        model = joblib.load("models/best_model.joblib")

    pred = model.predict(X_scaled)[0]
    return pred


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--csv", default="data/AAPL_5y_1d.csv")
    args=p.parse_args()
    predict_last(args.csv)
