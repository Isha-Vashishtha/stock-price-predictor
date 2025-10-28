# stock-price-predictor
An interactive machine learning project that predicts future stock prices based on historical data.
This project uses multiple ML models and feature engineering to forecast the next day’s closing price of a given stock ticker (e.g., AAPL).

# 🚀 Features
📊 Data Download — Automatically fetches 5-year stock data using Yahoo Finance API.
⚙️ Feature Engineering — Adds rolling averages, lag features, and returns for better prediction.
🤖 Model Training — Trains and compares Linear Regression and XGBoost models.
🧠 Prediction Interface — Predicts the next closing price using a trained model.
🌐 Streamlit Web App — Simple and interactive UI for real-time stock predictions.

# Project Structure
stock-price-predictor/
│
├── data/                     # Contains downloaded stock data
│   └── AAPL_5y_1d.csv
│
├── models/                   # Saved trained models and scalers
│   ├── linear_model.joblib
│   ├── xgb_model.joblib
│   ├── best_model.joblib
│   ├── feature_columns.joblib
│   └── scaler.joblib
│
├── src/
│   ├── download_data.py      # Downloads stock data
│   ├── features.py           # Generates and processes features
│   ├── train_stock.py        # Trains ML models
│   ├── predict_stock.py      # Loads trained model for predictions
│   └── __init__.py
│
├── app.py                    # Streamlit web app
├── requirements.txt          # Dependencies
├── LICENSE
└── README.md
