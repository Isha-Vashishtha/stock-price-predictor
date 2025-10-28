# src/train_stock.py
import pandas as pd
import numpy as np
import joblib, os
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from src.features import make_features

def train(csv_path, out_dir='models', test_size=0.2, random_state=42):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    feat = make_features(df)

    X = feat.drop(columns=['target_1'])
    y = feat['target_1'].values

    # Keep only numeric features
    X = X.select_dtypes(include=[np.number])

    # Time-based split (no shuffle)
    split_idx = int(len(X)*(1-test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- Linear Regression ---
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    y_pred_lr = lr.predict(X_test_s)
    mse_lr = mean_squared_error(y_test, y_pred_lr)
    print("Linear Regression MSE:", mse_lr)
    joblib.dump(lr, os.path.join(out_dir, "linear_model.joblib"))

    # --- XGBoost ---
    xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=random_state)
    xgb.fit(X_train_s, y_train)
    y_pred_xgb = xgb.predict(X_test_s)
    mse_xgb = mean_squared_error(y_test, y_pred_xgb)
    print("XGBoost MSE:", mse_xgb)
    joblib.dump(xgb, os.path.join(out_dir, "xgb_model.joblib"))

    # --- Save the best model ---
    best = xgb if mse_xgb < mse_lr else lr
    joblib.dump(best, os.path.join(out_dir, "best_model.joblib"))

    # --- Save scaler & features ---
    joblib.dump(scaler, os.path.join(out_dir, "scaler.joblib"))
    joblib.dump(X.columns.tolist(), os.path.join(out_dir, "feature_columns.joblib"))

    print("✅ Models and artifacts saved in", out_dir)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/AAPL_5y_1d.csv")
    p.add_argument("--out", default="models")
    args = p.parse_args()
    train(args.csv, args.out)
