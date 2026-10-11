import os, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from src.features import add_features as _base_features, add_target


TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
TRAIN_END, VAL_END = "2021-12-31", "2023-12-31"

def add_features(df):
    return add_target(df, _base_features(df)).dropna()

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
