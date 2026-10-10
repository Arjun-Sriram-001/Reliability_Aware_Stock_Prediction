import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def add_features(df):
    c = df["Close"]; f = pd.DataFrame(index=df.index)
    f["ret_1"], f["ret_5"], f["ret_10"] = c.pct_change(1), c.pct_change(5), c.pct_change(10)
    d = c.diff()
    gain = d.clip(lower=0).rolling(14).mean()
    loss = (-d.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / loss)
    for w in (10, 20, 50):
        f[f"sma_{w}_ratio"] = c / c.rolling(w).mean() - 1
        f[f"ema_{w}_ratio"] = c / c.ewm(span=w, adjust=False).mean() - 1
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd"] = macd / c
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["bb_width"] = 4 * c.rolling(20).std() / c.rolling(20).mean()
    f["vol_10"] = f["ret_1"].rolling(10).std()
    f["vol_20"] = f["ret_1"].rolling(20).std()
    f["volume_chg"] = df["Volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    f["hl_range"] = (df["High"] - df["Low"]) / c
    return f
 
def add_target(df, f):
    nxt = df["Close"].shift(-1)
    f["target"] = (nxt > df["Close"]).astype(float)
    f.loc[nxt.isna(), "target"] = np.nan        # last day has no label yet
    return f

if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
    
    all_data = []
    
    for t in TICKERS:
        df = pd.read_csv(f"data/raw/{t}.csv", index_col=0, parse_dates=True)
        f = add_features(df)
        full = add_target(df, f)
        
        full["split"] = "train"
        full.loc["2022-01-01":"2023-12-31", "split"] = "val"
        full.loc["2024-01-01":, "split"] = "test"
        
        full["ticker"] = t
        
        full = full.dropna()
        all_data.append(full)
        
    combined = pd.concat(all_data)
    combined.to_csv("data/processed/features.csv")
    print("Features engineered and saved to data/processed/features.csv")
