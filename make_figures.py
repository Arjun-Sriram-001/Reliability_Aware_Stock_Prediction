"""Report figures. Run from the repo root:  python make_figures.py   (saves PNGs to reports/figures/)"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("reports", "figures"); os.makedirs(OUT, exist_ok=True)
TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
P = os.path.join("data", "predictions")
saved = []

def save(fig, name):
    path = os.path.join(OUT, name); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig); saved.append(path)

# 1) closing prices indexed to 100, with the train / validation / test periods shaded
fig, ax = plt.subplots(figsize=(11, 4.5))
for t in TICKERS:
    c = pd.read_csv(os.path.join("data", "raw", f"{t}.csv"), index_col=0, parse_dates=True)["Close"]
    ax.plot(c.index, 100 * c / c.iloc[0], lw=1, label=t)
for a, b, col, lab in [("2015-01-01", "2021-12-31", "#E5E7EB", "train"), ("2022-01-01", "2023-12-31", "#FDE68A", "validation"), ("2024-01-01", "2026-10-01", "#BFDBFE", "test")]:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=col, alpha=0.5, label=lab)
ax.set_yscale("log"); ax.set_ylabel("Price, indexed to 100 (log scale)"); ax.set_title("Closing prices and data splits")
ax.legend(ncol=4, fontsize=8); ax.grid(alpha=0.3)
save(fig, "fig1_prices_and_splits.png")

# 2) class balance: share of UP days per split and stock
f = pd.read_csv(os.path.join("data", "processed", "features.csv"), index_col=0, parse_dates=True)
bal = f.groupby(["ticker", "split"])["target"].mean().unstack()[["train", "val", "test"]]
bal.loc["ALL (pooled)"] = f.groupby("split")["target"].mean()[["train", "val", "test"]]
fig, ax = plt.subplots(figsize=(10, 4.5))
bal.plot.bar(ax=ax, color=["#9CA3AF", "#F59E0B", "#2563EB"], width=0.8)
ax.axhline(0.5, color="red", ls="--", lw=1); ax.set_ylim(0.4, 0.6); ax.set_ylabel("Share of UP days")
ax.set_title("Class balance: always predicting UP scores about 50%"); ax.set_xlabel(""); plt.setp(ax.get_xticklabels(), rotation=20)
ax.grid(alpha=0.3, axis="y")
save(fig, "fig2_class_balance.png")

# 3) correlation between the features (training rows only)
cols = [c for c in f.columns if c not in ("target", "split", "ticker")]
corr = f[f["split"] == "train"][cols].corr()
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=8)
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=8)
fig.colorbar(im, ax=ax, fraction=0.046); ax.set_title("Feature correlations (training rows)")
save(fig, "fig3_feature_correlation.png")

# 4) test accuracy of every model with a 95% interval, against the always-UP baseline
names = [("LR", "LR"), ("SVM", "SVM"), ("RF", "RF"), ("MLP", "MLP"), ("lstm", "LSTM"), ("gru", "GRU"), ("attn_gru", "Attn-GRU")]
labels, accs, errs, base = [], [], [], None
for key, lab in names:
    path = os.path.join(P, f"{key}.csv")
    if not os.path.exists(path): continue
    d = pd.read_csv(path); d = d[d["split"] == "test"]
    a = float((d["pred_label"] == d["true_label"]).mean()); n = len(d)
    labels.append(lab); accs.append(a); errs.append(1.96 * np.sqrt(a * (1 - a) / n))
    base = float(d["true_label"].mean()) if base is None else base
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(labels, accs, yerr=errs, capsize=5, color="#2563EB", alpha=0.85)
ax.axhline(0.5, color="red", ls="--", lw=1, label="coin flip (50%)")
if base is not None: ax.axhline(base, color="black", ls=":", lw=1.5, label=f"always-UP baseline ({base:.1%})")
ax.set_ylim(0.42, 0.58); ax.set_ylabel("Test accuracy"); ax.set_title("Test accuracy with 95% interval (all models near chance)")
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
save(fig, "fig4_model_accuracy.png")

# 5) what the attention model looked at (averages over all test windows)
ap, bp = os.path.join(P, "attn_alpha_test.npy"), os.path.join(P, "attn_beta_test.npy")
if os.path.exists(ap) and os.path.exists(bp):
    alpha, beta = np.load(ap), np.load(bp)
    imp = pd.Series(alpha.mean(axis=(0, 1)), index=cols).sort_values()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    a1.barh(imp.index, imp.values, color="#2563EB"); a1.axvline(1 / len(cols), color="red", ls="--", label="uniform")
    a1.set_title("Feature attention (mean)"); a1.legend(fontsize=8)
    days = [f"t-{k}" for k in range(beta.shape[1] - 1, -1, -1)]
    a2.bar(days, beta.mean(axis=0), color="#7C3AED"); a2.axhline(1 / beta.shape[1], color="red", ls="--", label="uniform")
    a2.set_ylim(0, 0.1); a2.set_title("Temporal attention (mean)"); a2.legend(fontsize=8); plt.setp(a2.get_xticklabels(), rotation=90, fontsize=7)
    save(fig, "fig5_attention.png")
else:
    print("Attention arrays not found; run train_attn.py to create fig5.")

print("Saved:"); [print("  ", s) for s in saved]
