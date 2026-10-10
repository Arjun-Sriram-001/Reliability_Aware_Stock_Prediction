import pandas as pd
for name in ["gru", "lstm", "attn_gru"]:
    d = pd.read_csv(f"data/predictions/{name}.csv"); t = d[d.split == "test"].copy()
    t["conf"] = (t.p_up - 0.5).abs()
    t["correct"] = (t.pred_label == t.true_label).astype(int)
    t["bucket"] = pd.qcut(t.conf, 4, labels=["lowest", "low-mid", "high-mid", "highest"])
    print(name, "| p_up range:", round(t.p_up.min(), 3), "to", round(t.p_up.max(), 3))
    print(t.groupby("bucket", observed=True)["correct"].agg(["mean", "count"]).round(3), "\n")