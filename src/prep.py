import os, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
TRAIN_END, VAL_END = "2021-12-31", "2023-12-31"

def add_features(df):
    c = df["Close"]; f = pd.DataFrame(index=df.index)
    f["ret_1"], f["ret_5"], f["ret_10"] = c.pct_change(1), c.pct_change(5), c.pct_change(10)
    d = c.diff(); g = d.clip(lower=0).rolling(14).mean(); l = (-d.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + g / l)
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
    nxt = c.shift(-1)
    f["target"] = (nxt > c).astype(float); f.loc[nxt.isna(), "target"] = np.nan
    return f.dropna()

def make_sequences(X, y, T=20):
    Xs = np.stack([X[i - T + 1:i + 1] for i in range(T - 1, len(X))])
    return Xs.astype("float32"), y[T - 1:].astype("float32")

def build_all(raw_dir=os.path.join("data", "raw"), T=20):
    feats = {t: add_features(pd.read_csv(os.path.join(raw_dir, f"{t}.csv"), index_col=0, parse_dates=True))
             for t in TICKERS}
    cols = [c for c in next(iter(feats.values())).columns if c != "target"]
    train_rows = pd.concat([f.loc[:TRAIN_END, cols] for f in feats.values()])
    scaler = StandardScaler().fit(train_rows)                      # TRAIN ONLY
    out = {k: dict(X=[], y=[], date=[], stock=[]) for k in ("train", "val", "test")}
    for t, f in feats.items():
        Xs, ys = make_sequences(scaler.transform(f[cols]), f["target"].values, T)
        dates = f.index[T - 1:]                                     # date of the LAST day in each window
        split = np.where(dates <= TRAIN_END, "train", np.where(dates <= VAL_END, "val", "test"))
        for k in out:
            m = split == k
            out[k]["X"].append(Xs[m]); out[k]["y"].append(ys[m])
            out[k]["date"] += list(dates[m]); out[k]["stock"] += [t] * int(m.sum())
    for k in out:
        out[k]["X"] = np.concatenate(out[k]["X"]); out[k]["y"] = np.concatenate(out[k]["y"])
    return out, cols, scaler
