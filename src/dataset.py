import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

class StockSequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def create_sequences(df, window_size=20, is_test=False):
    df = df.dropna(subset=["target"])
    
    ret_next = df["ret_1"].shift(-1).values
    
    features = df.drop(columns=["target", "split", "ticker"])
    target = df["target"].values
    
    X, y = [], []
    for i in range(len(features) - window_size + 1):
        if not is_test:
            nr = ret_next[i+window_size-1]
            if not np.isnan(nr) and abs(nr) < 0.001:
                continue
                
        X.append(features.iloc[i:i+window_size].values)
        y.append(target[i+window_size-1])
        
    return np.array(X), np.array(y)

def get_dataloaders(features_path="data/processed/features.csv", window_size=20, batch_size=32):
    df = pd.read_csv(features_path, index_col=0, parse_dates=True)
    
    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []
    X_test_list, y_test_list = [], []
    
    scalers = {}
    
    for ticker in df["ticker"].unique():
        ticker_df = df[df["ticker"] == ticker]
        
        train_df = ticker_df[ticker_df["split"] == "train"].copy()
        val_df = ticker_df[ticker_df["split"] == "val"].copy()
        test_df = ticker_df[ticker_df["split"] == "test"].copy()
        
        feature_cols = train_df.drop(columns=["target", "split", "ticker"]).columns
        scaler = StandardScaler()
        train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
        if not val_df.empty:
            val_df[feature_cols] = scaler.transform(val_df[feature_cols])
        if not test_df.empty:
            test_df[feature_cols] = scaler.transform(test_df[feature_cols])
            
        scalers[ticker] = scaler
        
        if not train_df.empty:
            X_tr, y_tr = create_sequences(train_df, window_size, is_test=False)
            if len(X_tr) > 0:
                X_train_list.append(X_tr)
                y_train_list.append(y_tr)
                
        if not val_df.empty:
            X_v, y_v = create_sequences(val_df, window_size, is_test=True)
            if len(X_v) > 0:
                X_val_list.append(X_v)
                y_val_list.append(y_v)
                
        if not test_df.empty:
            X_te, y_te = create_sequences(test_df, window_size, is_test=True)
            if len(X_te) > 0:
                X_test_list.append(X_te)
                y_test_list.append(y_te)
                
    X_train = np.concatenate(X_train_list) if X_train_list else np.array([])
    y_train = np.concatenate(y_train_list) if y_train_list else np.array([])
    X_val = np.concatenate(X_val_list) if X_val_list else np.array([])
    y_val = np.concatenate(y_val_list) if y_val_list else np.array([])
    X_test = np.concatenate(X_test_list) if X_test_list else np.array([])
    y_test = np.concatenate(y_test_list) if y_test_list else np.array([])
    
    train_loader = DataLoader(StockSequenceDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(StockSequenceDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(StockSequenceDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, scalers

if __name__ == "__main__":
    train_l, val_l, test_l, scalers = get_dataloaders()
    for batch_x, batch_y in train_l:
        print(f"Train batch shape: X={batch_x.shape}, y={batch_y.shape}")
        break
