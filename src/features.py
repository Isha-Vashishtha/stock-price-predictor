import pandas as pd

def make_features(df):
    print("✅ Starting feature creation...")
    print("Columns:", df.columns.tolist())
    print("Data types before conversion:\n", df.dtypes.head())

    # Ensure consistent column names
    df.columns = df.columns.str.strip()

    # Convert all columns to numeric (force)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    print("✅ Converted all columns to numeric.")
    print("Data types after conversion:\n", df.dtypes.head())

    # Drop missing Close values
    if 'Close' not in df.columns:
        raise ValueError("❌ 'Close' column not found in dataset columns.")
    print("✅ 'Close' column found.")

    df = df.dropna(subset=['Close'])
    print("✅ Dropped rows with missing Close. Shape:", df.shape)

    # Debug: print a few values
    print("Sample Close values:", df['Close'].head())

    # Basic features
    df['return'] = df['Close'].pct_change(fill_method=None)
    print("✅ Added return feature.")

    df['vol_moving_avg'] = df['Volume'].rolling(window=10, min_periods=1).mean()
    print("✅ Added vol_moving_avg feature.")

    df['price_moving_avg'] = df['Close'].rolling(window=10, min_periods=1).mean()
    print("✅ Added price_moving_avg feature.")

    # Lag features
    df['target_1'] = df['Close'].shift(-1)
    print("✅ Added target_1 feature.")

    # Drop NaNs created by rolling and shifting
    df = df.dropna()
    print("✅ Dropped NaNs after rolling/shift. Shape:", df.shape)

    # Keep only numeric columns
    df = df.select_dtypes(include='number')
    print("✅ Final numeric columns only. Shape:", df.shape)

    return df
