import os, numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, roc_auc_score
from src.prep import build_all
from src.attention import AttnGRU, explain
from src.models_dl import fit, set_seed

data, cols, _ = build_all(T=20)
tr, va, te = data["train"], data["val"], data["test"]
print("ALWAYS-UP baseline  val:", round(va["y"].mean(), 3), " test:", round(te["y"].mean(), 3))

set_seed(42)
model = fit(AttnGRU(len(cols), hidden=64, dropout=0.3), tr["X"], tr["y"], va["X"], va["y"])
os.makedirs("models", exist_ok=True); os.makedirs(os.path.join("data", "predictions"), exist_ok=True)
torch.save(model.state_dict(), os.path.join("models", "attn_gru.pt"))

rows, att = [], {}
for name, d in (("val", va), ("test", te)):
    p, alpha, beta = explain(model, d["X"]); pred = (p > 0.5).astype(int)
    print(f"attn_gru {name}: acc {accuracy_score(d['y'], pred):.3f} | AUC {roc_auc_score(d['y'], p):.3f}")
    rows.append(pd.DataFrame({"date": d["date"], "stock": d["stock"], "p_up": p,
                              "pred_label": pred, "true_label": d["y"].astype(int), "split": name}))
    att[name] = (alpha, beta)
pd.concat(rows).to_csv(os.path.join("data", "predictions", "attn_gru.csv"), index=False)
np.save(os.path.join("data", "predictions", "attn_alpha_test.npy"), att["test"][0])
np.save(os.path.join("data", "predictions", "attn_beta_test.npy"), att["test"][1])

alpha, beta = att["test"]
print("\nFeature importance (mean input attention over test windows):")
print(pd.Series(alpha.mean(axis=(0, 1)), index=cols).sort_values(ascending=False).round(3).head(8))
print("\nTemporal attention, oldest day (t-19) -> latest day (t-0):")
print(beta.mean(axis=0).round(3))
