# src/download_data.py
import yfinance as yf
import os
import pandas as pd

def download(ticker='AAPL', period='5y', interval='1d', out_dir='data'):
    os.makedirs(out_dir, exist_ok=True)
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    df.to_csv(os.path.join(out_dir, f"{ticker}_{period}_{interval}.csv"))
    print("Saved:", os.path.join(out_dir, f"{ticker}_{period}_{interval}.csv"))
    return df

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--period", default="5y")
    p.add_argument("--interval", default="1d")
    args = p.parse_args()
    download(args.ticker, args.period, args.interval)
