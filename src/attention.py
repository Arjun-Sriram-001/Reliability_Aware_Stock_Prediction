import numpy as np, torch, torch.nn as nn

class AttnGRU(nn.Module):
    """Simplified DA-RNN-style model.
    1) INPUT attention: at every day, decide which FEATURES matter (weights alpha, sum to 1).
    2) GRU reads the re-weighted features day by day.
    3) TEMPORAL attention: decide which past DAYS matter (weights beta, sum to 1).
    4) A context vector -> one logit for 'UP tomorrow'.
    """
    def __init__(self, n_features, hidden=64, dropout=0.3):
        super().__init__()
        self.hidden = hidden
        self.feat_score = nn.Linear(n_features + hidden, n_features)   # input attention
        self.cell = nn.GRUCell(n_features, hidden)
        self.Wh = nn.Linear(hidden, hidden)                             # temporal attention
        self.Wl = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x, return_att=False):          # x: (B, T, F)
        B, T, nF = x.shape
        h = x.new_zeros(B, self.hidden)
        hs, alphas = [], []
        for t in range(T):
            xt = x[:, t]                                                       # (B, F)
            a = torch.softmax(self.feat_score(torch.cat([xt, h], dim=1)), 1)   # (B, F), sums to 1
            h = self.cell(xt * a * nF, h)             # * nF keeps the input scale (uniform attention = unchanged)
            hs.append(h); alphas.append(a)
        hs = torch.stack(hs, dim=1)                   # (B, T, H)  hidden state after each day
        alphas = torch.stack(alphas, dim=1)           # (B, T, F)
        score = self.v(torch.tanh(self.Wh(hs) + self.Wl(h).unsqueeze(1))).squeeze(-1)   # (B, T)
        beta = torch.softmax(score, dim=1)            # (B, T), sums to 1
        context = (beta.unsqueeze(-1) * hs).sum(dim=1)                          # (B, H)
        logit = self.out(self.drop(torch.cat([context, h], dim=1))).squeeze(-1)
        return (logit, alphas, beta) if return_att else logit

def explain(model, X, batch=512):
    """Returns p_up (N,), feature attention (N, T, F), temporal attention (N, T)."""
    model.eval(); ps, al, be = [], [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            lg, a, b = model(torch.tensor(X[i:i + batch]), return_att=True)
            ps.append(torch.sigmoid(lg).numpy()); al.append(a.numpy()); be.append(b.numpy())
    return np.concatenate(ps), np.concatenate(al), np.concatenate(be)
