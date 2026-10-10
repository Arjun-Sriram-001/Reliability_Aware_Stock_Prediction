import os, pandas as pd, yfinance as yf
 
TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
START, END = "2015-01-01", "2026-10-03"   # END is exclusive: last row = Oct 2
 
def download(ticker):
    df = yf.download(ticker, start=START, end=END,
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):      # newer yfinance versions
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df = df[~df.index.duplicated()].sort_index()
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    return df.dropna()
 
if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    for t in TICKERS:
        d = download(t)
        d.to_csv(f"data/raw/{t}.csv")
        print(t, d.shape, d.index.min().date(), d.index.max().date())
