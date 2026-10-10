"""Checks that true_label in every prediction file equals 'Close(t+1) > Close(t)' computed from data/raw."""
import glob, os
import pandas as pd

raw = {}
for f in glob.glob(os.path.join("data", "raw", "*.csv")):
    d = pd.read_csv(f, index_col=0, parse_dates=True)
    raw[os.path.basename(f)[:-4]] = (d["Close"].shift(-1) > d["Close"]).astype(float).where(d["Close"].shift(-1).notna())

for f in sorted(glob.glob(os.path.join("data", "predictions", "*.csv"))):
    p = pd.read_csv(f, parse_dates=["date"])
    expected = pd.Series([raw[s].get(d) for s, d in zip(p["stock"], p["date"])])
    bad = (expected.values != p["true_label"].values)
    print(f"{os.path.basename(f):14s} rows {len(p):5d} | label mismatches: {bad.sum():5d} ({bad.mean()*100:.1f}%)"
          f" | rows per stock: {p['stock'].nunique()} stocks")
