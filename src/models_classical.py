import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

def train_baselines():
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    os.makedirs("data/predictions", exist_ok=True)
    
    models = {
        "LR": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(kernel='rbf', probability=True, random_state=42),
        "RF": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
    }
    
    results = []
    all_preds = {name: [] for name in models.keys()}
    
    tickers = df["ticker"].unique()
    
    for ticker in tickers:
        tdf = df[df["ticker"] == ticker].copy()
        
        train = tdf[tdf["split"] == "train"]
        val = tdf[tdf["split"] == "val"]
        test = tdf[tdf["split"] == "test"]
        
        X_cols = train.drop(columns=["target", "split", "ticker"]).columns
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train[X_cols])
        y_train = train["target"].values
        
        X_val = scaler.transform(val[X_cols])
        y_val = val["target"].values
        
        X_test = scaler.transform(test[X_cols])
        y_test = test["target"].values
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            
            # Predict on val
            val_p_up = model.predict_proba(X_val)[:, 1]
            val_pred = (val_p_up >= 0.5).astype(float)
            
            # Predict on test
            test_p_up = model.predict_proba(X_test)[:, 1]
            test_pred = (test_p_up >= 0.5).astype(float)
            
            # Collect results for evaluation (test set)
            acc = accuracy_score(y_test, test_pred)
            f1 = f1_score(y_test, test_pred)
            try:
                auc = roc_auc_score(y_test, test_p_up)
            except:
                auc = np.nan
            cm = confusion_matrix(y_test, test_pred)
            
            results.append({
                "model": name,
                "ticker": ticker,
                "accuracy": acc,
                "f1": f1,
                "roc_auc": auc
            })
            
            # Save predictions
            # format: date, stock, split, p_up, pred_label, true_label
            val_res = pd.DataFrame({
                "date": val.index,
                "stock": ticker,
                "split": "val",
                "p_up": val_p_up,
                "pred_label": val_pred,
                "true_label": y_val
            })
            test_res = pd.DataFrame({
                "date": test.index,
                "stock": ticker,
                "split": "test",
                "p_up": test_p_up,
                "pred_label": test_pred,
                "true_label": y_test
            })
            
            all_preds[name].append(pd.concat([val_res, test_res]))
            
    # Compile metrics
    res_df = pd.DataFrame(results)
    print("\n--- Baseline Results (Test Set) ---")
    print(res_df.groupby("model").mean(numeric_only=True))
    
    # Save predictions
    for name in models.keys():
        pred_df = pd.concat(all_preds[name])
        pred_df.to_csv(f"data/predictions/{name}.csv", index=False)
        print(f"Saved {name} predictions to data/predictions/{name}.csv")

if __name__ == "__main__":
    train_baselines()
