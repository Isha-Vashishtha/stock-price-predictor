# app_streamlit.py
import streamlit as st
import subprocess, os
from src.predict_stock import predict_last

st.title("Stock Price Predictor (Demo)")
ticker = st.text_input("Ticker", "AAPL")
if st.button("Download & Predict (uses saved model features)"):
    # Download into data/ and run prediction
    out_csv = f"data/{ticker}_5y_1d.csv"
    os.system(f"python src/download_data.py --ticker {ticker} --period 5y --interval 1d")
    try:
        pred = predict_last(out_csv)
        st.write(f"Predicted next close for {ticker}: {pred:.2f}")
    except Exception as e:
        st.error(str(e))
