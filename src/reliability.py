import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.risk import compute_position_size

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
    wide = None
    for m in models:
        d = preds[m][["stock", "date", "p_up"]].rename(columns={"p_up": m})
        wide = d if wide is None else wide.merge(d, on=["stock", "date"], how="inner")
    wide["uncertainty"] = wide[models].std(axis=1)
    main_pred = main_pred.merge(wide[["stock", "date", "uncertainty"]], on=["stock", "date"], how="left")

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
    
    meta_model = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    meta_model.fit(X_val, y_val)
    
    train_val["reliability_score"] = meta_model.predict_proba(X_val)[:, 1]
    
    # 5. Choose tau: trade the top 30% of validation scores (a coverage rule, so it does not fit noise)
    best_tau = float(train_val["reliability_score"].quantile(0.70))
    traded = train_val[train_val["reliability_score"] >= best_tau]
    best_acc = traded["is_correct"].mean()
    print(f"Chosen tau on validation: {best_tau:.3f} (top 30% of scores; Val Acc: {best_acc:.3f}, in-sample)")
    
    # Apply to test
    X_test = test[features_meta].fillna(0)
    test["reliability_score"] = meta_model.predict_proba(X_test)[:, 1]
    test["TRADE"] = (test["reliability_score"] >= best_tau).astype(int)

    test["position_size"] = test.apply(
        lambda r: compute_position_size(
            r["reliability_score"],
            r["uncertainty"],
            r["vol_20"],
            r["calibrated_p_up"],
        ),
        axis=1,
    )

    test.to_csv("data/predictions/final_test_with_reliability.csv", index=False)
    
    all_acc = test["is_correct"].mean()
    trade_acc = test[test["TRADE"] == 1]["is_correct"].mean()
    coverage = test["TRADE"].mean()
    
    print(f"Test Accuracy (All days): {all_acc:.3f}")
    print(f"Test Accuracy (TRADE days): {trade_acc:.3f}")
    print(f"Coverage: {coverage:.1%}")

if __name__ == "__main__":
    build_reliability()
