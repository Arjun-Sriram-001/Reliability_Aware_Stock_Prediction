import os, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from src.prep import build_all
from src.models_dl import RNNClassifier, fit, predict_proba, set_seed

data, cols, _ = build_all(T=20)
tr, va, te = data["train"], data["val"], data["test"]
print("windows  train/val/test:", len(tr["y"]), len(va["y"]), len(te["y"]), "| features:", len(cols))
print("ALWAYS-UP baseline  val:", round(va["y"].mean(), 3), " test:", round(te["y"].mean(), 3))

os.makedirs(os.path.join("data", "predictions"), exist_ok=True)
for cell in ("gru", "lstm"):
    print(f"\n=== {cell.upper()} ===")
    set_seed(42)
    model = RNNClassifier(len(cols), hidden=64, layers=1, dropout=0.3, cell=cell)
    model = fit(model, tr["X"], tr["y"], va["X"], va["y"])
    rows = []
    for name, d in (("val", va), ("test", te)):
        p = predict_proba(model, d["X"]); pred = (p > 0.5).astype(int)
        print(f"{cell} {name}: acc {accuracy_score(d['y'], pred):.3f} | AUC {roc_auc_score(d['y'], p):.3f}")
        rows.append(pd.DataFrame({"date": d["date"], "stock": d["stock"], "p_up": p,
                                  "pred_label": pred, "true_label": d["y"].astype(int), "split": name}))
    pd.concat(rows).to_csv(os.path.join("data", "predictions", f"{cell}.csv"), index=False)
print("\nSaved predictions to data/predictions/")
