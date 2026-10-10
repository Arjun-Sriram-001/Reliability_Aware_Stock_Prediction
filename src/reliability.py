import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

def build_reliability():
    models = ["LR", "SVM", "RF", "MLP", "lstm", "gru", "attn_gru"]
    preds = {}
    for m in models:
        preds[m] = pd.read_csv(f"data/predictions/{m}.csv", parse_dates=["date"])
        
    main_pred = preds["attn_gru"].copy()
    main_pred = main_pred.sort_values(by=["stock", "date"]).reset_index(drop=True)
    
    # 1. Calibration
    val_idx = main_pred["split"] == "val"
    test_idx = main_pred["split"] == "test"
    
    calibrator = LogisticRegression()
    calibrator.fit(main_pred.loc[val_idx, ["p_up"]], main_pred.loc[val_idx, "true_label"])
    main_pred["calibrated_p_up"] = main_pred["p_up"]
    main_pred.loc[val_idx, "calibrated_p_up"] = calibrator.predict_proba(main_pred.loc[val_idx, ["p_up"]])[:, 1]
    main_pred.loc[test_idx, "calibrated_p_up"] = calibrator.predict_proba(main_pred.loc[test_idx, ["p_up"]])[:, 1]
    
    main_pred["confidence"] = np.abs(main_pred["calibrated_p_up"] - 0.5) * 2
    
    # 2. Uncertainty
    all_p_up = pd.DataFrame({m: preds[m]["p_up"] for m in models})
    main_pred["uncertainty"] = all_p_up.std(axis=1)
    
    # 3. Context
    features = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    features["date"] = pd.to_datetime(features.index)
    
    main_pred = main_pred.merge(features[["date", "ticker", "vol_20"]], left_on=["date", "stock"], right_on=["date", "ticker"], how="left")
    
    main_pred["is_correct"] = (main_pred["pred_label"] == main_pred["true_label"]).astype(int)
    main_pred["recent_acc"] = main_pred.groupby("stock")["is_correct"].transform(lambda x: x.rolling(20, min_periods=1).mean().shift(1).fillna(0.5))
    
    # 4. Meta-model
    train_val = main_pred[main_pred["split"] == "val"].copy()
    train_val = train_val.dropna(subset=["vol_20"])
    test = main_pred[main_pred["split"] == "test"].copy()
    
    features_meta = ["confidence", "uncertainty", "vol_20", "recent_acc"]
    X_val = train_val[features_meta]
    y_val = train_val["is_correct"]
    
    meta_model = LogisticRegression(random_state=42)
    meta_model.fit(X_val, y_val)
    
    train_val["reliability_score"] = meta_model.predict_proba(X_val)[:, 1]
    
    # 5. Choose tau
    best_tau = 0.5
    best_acc = 0
    for tau in np.arange(0.4, 0.8, 0.02):
        traded = train_val[train_val["reliability_score"] >= tau]
        if len(traded) > 20:
            acc = traded["is_correct"].mean()
            if acc > best_acc:
                best_acc = acc
                best_tau = tau
                
    print(f"Chosen tau on validation: {best_tau:.2f} (Val Acc: {best_acc:.3f})")
    
    # Apply to test
    X_test = test[features_meta].fillna(0)
    test["reliability_score"] = meta_model.predict_proba(X_test)[:, 1]
    test["TRADE"] = (test["reliability_score"] >= best_tau).astype(int)
    
    test.to_csv("data/predictions/final_test_with_reliability.csv", index=False)
    
    all_acc = test["is_correct"].mean()
    trade_acc = test[test["TRADE"] == 1]["is_correct"].mean()
    coverage = test["TRADE"].mean()
    
    print(f"Test Accuracy (All days): {all_acc:.3f}")
    print(f"Test Accuracy (TRADE days): {trade_acc:.3f}")
    print(f"Coverage: {coverage:.1%}")

if __name__ == "__main__":
    build_reliability()
