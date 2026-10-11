"""Sanity checks for src/reliability.py (run from the repo root, after python src/reliability.py)."""
import numpy as np, pandas as pd

MODELS = ["LR", "SVM", "RF", "MLP", "lstm", "gru", "attn_gru"]
P = "data/predictions/"

# 1) reliability.py builds `uncertainty` by position, so all 7 files must list rows in the same order
base = pd.read_csv(P + "attn_gru.csv", parse_dates=["date"])
print("1) Same row order as attn_gru.csv (share of rows with identical stock+date at the same position):")
for m in MODELS:
    d = pd.read_csv(P + f"{m}.csv", parse_dates=["date"])
    n = min(len(d), len(base))
    same = ((d["stock"].values[:n] == base["stock"].values[:n]) & (d["date"].values[:n] == base["date"].values[:n])).mean()
    print(f"   {m:9s} {same:6.1%}   ({len(d)} rows)")

# 2) recompute the model-disagreement (std of p_up across the 7 models) by matching stock+date
wide = None
for m in MODELS:
    d = pd.read_csv(P + f"{m}.csv", parse_dates=["date"])[["stock", "date", "p_up"]].rename(columns={"p_up": m})
    wide = d if wide is None else wide.merge(d, on=["stock", "date"], how="inner")
wide["unc_matched"] = wide[MODELS].std(axis=1)
fin = pd.read_csv(P + "final_test_with_reliability.csv", parse_dates=["date"])
chk = fin.merge(wide[["stock", "date", "unc_matched"]], on=["stock", "date"], how="left")
print("\n2) Correlation: stored 'uncertainty' vs uncertainty matched by stock+date:",
      round(chk["uncertainty"].corr(chk["unc_matched"]), 3), "(should be 1.0)")

# 3) does the TRADE filter beat picking the same number of days at random?
c = fin["is_correct"].values.astype(float); t = fin["TRADE"].values == 1
n, k = len(c), int(t.sum())
print(f"\n3) Test days {n} | TRADE days {k} (coverage {k/n:.1%})")
if k == 0 or k == n:
    print("   TRADE flag is constant, nothing to compare."); raise SystemExit
print(f"   accuracy: all {c.mean():.3f} | TRADE {c[t].mean():.3f} | DON'T TRADE {c[~t].mean():.3f}")
rng = np.random.default_rng(0)
rand = np.array([c[rng.choice(n, k, replace=False)].mean() for _ in range(5000)])
print(f"   random subsets of the same size: mean {rand.mean():.3f}, 95% range {np.percentile(rand, 2.5):.3f} to {np.percentile(rand, 97.5):.3f}")
print(f"   p-value (share of random subsets at least as accurate as the TRADE days): {(rand >= c[t].mean()).mean():.3f}")
print("   Rule of thumb: p < 0.05 means the filter really picks better days; otherwise the gap is noise.")
