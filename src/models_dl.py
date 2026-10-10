import numpy as np, torch, torch.nn as nn

def set_seed(s=42):
    np.random.seed(s); torch.manual_seed(s)

class RNNClassifier(nn.Module):
    """GRU or LSTM that reads a (batch, T, n_features) window and outputs a logit for 'UP tomorrow'."""
    def __init__(self, n_features, hidden=64, layers=1, dropout=0.3, cell="gru"):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(n_features, hidden, layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.out(self.drop(h[:, -1])).squeeze(-1)

def fit(model, Xtr, ytr, Xva, yva, epochs=50, lr=1e-3, batch=64, patience=7):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xtr, ytr, Xva, yva = map(torch.tensor, (Xtr, ytr, Xva, yva))
    best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(len(Xtr))
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            opt.zero_grad(); lossf(model(Xtr[b]), ytr[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva), yva).item()
        print(f"epoch {ep+1:02d}  val loss {vl:.4f}")
        if vl < best:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print("early stopping"); break
    model.load_state_dict(state)
    return model

def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X))).numpy()
