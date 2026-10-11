"""Reliability-Aware Stock Prediction: Streamlit app.
Run from the repo root:  streamlit run app/app.py
Reads: data/raw/<ticker>.csv, data/predictions/final_test_with_reliability.csv (reliability module),
       data/predictions/<model>.csv and attn_alpha_test.npy / attn_beta_test.npy (optional)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.prep import add_features, TICKERS

st.set_page_config(page_title="Reliability-Aware Stock Prediction", layout="wide")
PRED = ROOT / "data" / "predictions"
MODELS = {"LR": "LR", "SVM": "SVM", "RF": "RF", "MLP": "MLP", "lstm": "LSTM", "gru": "GRU", "attn_gru": "Attention-GRU"}
GREEN, RED, BLUE = "#16A34A", "#DC2626", "#2563EB"
NEEDED = ["date", "stock", "p_up", "pred_label", "true_label", "calibrated_p_up", "uncertainty",
          "vol_20", "recent_acc", "reliability_score", "TRADE", "is_correct"]

# ---------------------------------------------------------------- data loading
@st.cache_data
def load_prices(t):
    return pd.read_csv(ROOT / "data" / "raw" / f"{t}.csv", index_col=0, parse_dates=True)

@st.cache_data
def indicators(t):
    df = load_prices(t).copy(); c = df["Close"]
    df["sma20"], df["sma50"] = c.rolling(20).mean(), c.rolling(50).mean()
    sd = c.rolling(20).std(); df["bb_up"], df["bb_lo"] = df["sma20"] + 2 * sd, df["sma20"] - 2 * sd
    d = c.diff(); g = d.clip(lower=0).rolling(14).mean(); l = (-d.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - 100 / (1 + g / l)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["macd"], df["macd_sig"] = macd, macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_sig"]
    vol = c.pct_change().rolling(20).std()
    df["vol_pct"] = vol.expanding(min_periods=60).apply(lambda a: (a <= a[-1]).mean(), raw=True)  # vs past days only
    return df

@st.cache_data
def feature_names():
    return [c for c in add_features(load_prices(TICKERS[0])).columns if c != "target"]

@st.cache_data
def load_final():
    p = PRED / "final_test_with_reliability.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, parse_dates=["date"])
    a = PRED / "attn_gru.csv"
    if a.exists():   # row number of each test day inside the attention arrays
        at = pd.read_csv(a, parse_dates=["date"]); at = at[at["split"] == "test"].reset_index(drop=True)
        at["att_row"] = at.index
        d = d.merge(at[["stock", "date", "att_row"]], on=["stock", "date"], how="left")
    else:
        d["att_row"] = np.nan
    return d.sort_values(["stock", "date"]).reset_index(drop=True)

@st.cache_data
def load_attention():
    a, b = PRED / "attn_alpha_test.npy", PRED / "attn_beta_test.npy"
    return (np.load(a), np.load(b)) if a.exists() and b.exists() else (None, None)

@st.cache_data
def model_table():
    rows = []
    for key, lab in MODELS.items():
        p = PRED / f"{key}.csv"
        if p.exists():
            t = pd.read_csv(p); t = t[t["split"] == "test"]
            rows.append({"Model": lab, "Test accuracy": round(float((t["pred_label"] == t["true_label"]).mean()), 3),
                         "Always-UP baseline": round(float(t["true_label"].mean()), 3), "Test days": len(t)})
    return pd.DataFrame(rows)

@st.cache_data
def random_pvalue(correct, trade, draws=3000):
    """Share of random subsets (same size as the TRADE set) that are at least as accurate as the TRADE days."""
    k, n = int(trade.sum()), len(correct)
    if k == 0 or k == n:
        return None, None
    rng = np.random.default_rng(0)
    rand = np.array([correct[rng.choice(n, k, replace=False)].mean() for _ in range(draws)])
    return float((rand >= correct[trade].mean()).mean()), (float(np.percentile(rand, 2.5)), float(np.percentile(rand, 97.5)))

# --------------------------------------------------------------------- checks
final = load_final()
if final is None:
    st.error("data/predictions/final_test_with_reliability.csv not found. Run:  python src/reliability.py"); st.stop()
missing = [c for c in NEEDED if c not in final.columns]
if missing:
    st.error(f"final_test_with_reliability.csv is missing columns: {missing}"); st.stop()

# --------------------------------------------------------------------- sidebar
st.sidebar.header("Controls")
stock = st.sidebar.selectbox("Select stock", sorted(final["stock"].unique()))
sp = final[final["stock"] == stock]
dates = sp["date"].dt.date.tolist()
sel = st.sidebar.selectbox("Prediction date (test period)", dates, index=len(dates) - 1)
lo, hi = float(final["reliability_score"].min()), float(final["reliability_score"].max())
traded_scores = final.loc[final["TRADE"] == 1, "reliability_score"]
tau0 = float(np.floor((traded_scores.min() if len(traded_scores) else final["reliability_score"].median()) * 1000) / 1000)
tau = st.sidebar.slider("Reliability threshold (tau)", round(lo - 0.01, 3), round(hi + 0.01, 3),
                        min(max(tau0, round(lo - 0.01, 3)), round(hi + 0.01, 3)), 0.001, format="%.3f")
window = st.sidebar.slider("History window (days)", 30, 250, 90, 10)
st.sidebar.caption(f"Default tau = threshold chosen by the reliability module ({tau0:.3f}).")
st.sidebar.caption("For education only. Not financial advice.")

# --------------------------------------------------------------- computations
pr = indicators(stock); ts = pd.Timestamp(sel)
row = sp[sp["date"] == ts].iloc[0]
p_up = float(row["p_up"]); direction = "UP" if int(row["pred_label"]) == 1 else "DOWN"
confidence = max(p_up, 1 - p_up)
rel = float(row["reliability_score"]); decision = "TRADE" if rel >= tau else "DON'T TRADE"
actual = "UP" if int(row["true_label"]) == 1 else "DOWN"
vol_pct = float(pr.loc[ts, "vol_pct"]) if ts in pr.index else float("nan")
trade_mask = (final["reliability_score"] >= tau).values
correct = final["is_correct"].values.astype(float)

st.title("Reliability-Aware Stock Prediction")
st.caption(f"{stock} | Attention-GRU | Direction -> Confidence -> Reliability -> Decision")
tab1, tab2 = st.tabs(["Prediction", "Model evaluation"])

# ------------------------------------------------------------------- tab 1
with tab1:
    left, right = st.columns([3, 1.3])
    h = pr.loc[:ts].tail(window)
    with left:
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.55, 0.2, 0.25], vertical_spacing=0.03)
        fig.add_trace(go.Candlestick(x=h.index, open=h["Open"], high=h["High"], low=h["Low"], close=h["Close"], name="Price",
                                     increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
        fig.add_trace(go.Scatter(x=h.index, y=h["sma20"], name="SMA 20", line=dict(color="#F59E0B", width=1.5)), 1, 1)
        fig.add_trace(go.Scatter(x=h.index, y=h["sma50"], name="SMA 50", line=dict(color="#7C3AED", width=1.5)), 1, 1)
        fig.add_trace(go.Scatter(x=h.index, y=h["bb_up"], line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
        fig.add_trace(go.Scatter(x=h.index, y=h["bb_lo"], line=dict(width=0), fill="tonexty", fillcolor="rgba(37,99,235,0.08)",
                                 name="Bollinger", hoverinfo="skip"), 1, 1)
        fig.add_trace(go.Scatter(x=[h.index[-1]], y=[h["Close"].iloc[-1]], mode="markers", name="Prediction day",
                                 marker=dict(size=13, symbol="triangle-up" if direction == "UP" else "triangle-down",
                                             color=GREEN if direction == "UP" else RED, line=dict(width=1, color="black"))), 1, 1)
        fig.add_trace(go.Scatter(x=h.index, y=h["rsi"], name="RSI(14)", line=dict(color=BLUE, width=1.5)), 2, 1)
        fig.add_hline(y=70, line_dash="dash", line_color=RED, row=2, col=1); fig.add_hline(y=30, line_dash="dash", line_color=GREEN, row=2, col=1)
        fig.add_trace(go.Bar(x=h.index, y=h["macd_hist"], name="MACD hist", marker_color=np.where(h["macd_hist"] >= 0, GREEN, RED), opacity=0.6), 3, 1)
        fig.add_trace(go.Scatter(x=h.index, y=h["macd"], name="MACD", line=dict(color=BLUE, width=1.2)), 3, 1)
        fig.add_trace(go.Scatter(x=h.index, y=h["macd_sig"], name="Signal", line=dict(color="#F59E0B", width=1.2)), 3, 1)
        fig.update_layout(height=640, margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                          legend=dict(orientation="h", y=1.04), template="plotly_white")
        fig.update_yaxes(range=[10, 90], row=2, col=1)
        st.plotly_chart(fig)

    with right:
        st.subheader("Prediction for next trading day")
        c1, c2 = st.columns(2)
        c1.metric("Direction", direction); c2.metric("Confidence", f"{confidence * 100:.1f}%")
        gl, gh = lo - 0.02, hi + 0.02
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=rel, number=dict(valueformat=".3f"), title=dict(text="Reliability score"),
            gauge=dict(axis=dict(range=[gl, gh]), bar=dict(color=GREEN if decision == "TRADE" else RED),
                       steps=[dict(range=[gl, max(min(tau, gh), gl)], color="#FECACA"), dict(range=[max(min(tau, gh), gl), gh], color="#BBF7D0")],
                       threshold=dict(line=dict(color="black", width=3), value=tau))))
        gauge.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(gauge)
        col = GREEN if decision == "TRADE" else RED
        st.markdown(f"<div style='background:{col};color:white;padding:14px;border-radius:10px;text-align:center;"
                    f"font-size:26px;font-weight:700'>{decision}</div>", unsafe_allow_html=True)
        st.markdown("**Why?**")
        unc_med = float(final["uncertainty"].median())
        st.markdown(f"- Model says **{direction}** with **{confidence * 100:.1f}%** probability.\n"
                    f"- Disagreement across the 7 models: **{row['uncertainty']:.3f}** "
                    f"({'higher' if row['uncertainty'] > unc_med else 'lower'} than the typical {unc_med:.3f}).\n"
                    f"- Volatility is at the **{vol_pct * 100:.0f}th percentile** of its history "
                    f"({'calm' if vol_pct < 0.4 else 'turbulent' if vol_pct > 0.7 else 'normal'}).\n"
                    f"- Accuracy of the last 20 predictions: **{row['recent_acc'] * 100:.0f}%**.\n"
                    f"- Reliability **{rel:.3f}** is {'at or above' if rel >= tau else 'below'} tau = **{tau:.3f}**.")
        st.caption(f"What actually happened next day: **{actual}** ({'prediction correct' if actual == direction else 'prediction wrong'}).")
        a_all = correct.mean(); a_tr = correct[trade_mask].mean() if trade_mask.any() else float("nan")
        st.info(f"Honest note: on the whole test set, accuracy is {a_all:.1%} on all days and {a_tr:.1%} on TRADE days at this tau. "
                "See the Model evaluation tab for whether that gap is real.")

    alpha, beta = load_attention()
    st.subheader("What the attention model looked at")
    if alpha is None or pd.isna(row["att_row"]):
        st.info("Attention files not found. Run train_attn.py to create data/predictions/attn_alpha_test.npy and attn_beta_test.npy.")
    else:
        i = int(row["att_row"]); a_i, b_i, names = alpha[i], beta[i], feature_names()
        days = [f"t-{k}" for k in range(len(b_i) - 1, -1, -1)]
        ca, cb = st.columns(2)
        imp = pd.Series(a_i.mean(axis=0), index=names).sort_values().tail(8)
        f1 = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=BLUE))
        f1.update_layout(title="Feature attention (avg over 20 days)", height=320, margin=dict(l=10, r=10, t=40, b=10), template="plotly_white")
        ca.plotly_chart(f1)
        f2 = go.Figure(go.Heatmap(z=a_i.T, x=days, y=names, colorscale="YlOrRd"))
        f2.update_layout(title="Feature attention by day", height=320, margin=dict(l=10, r=10, t=40, b=10))
        cb.plotly_chart(f2)
        f3 = go.Figure(go.Bar(x=days, y=b_i, marker_color="#7C3AED"))
        f3.update_layout(title="Temporal attention: which past days mattered", height=240, margin=dict(l=10, r=10, t=40, b=10), template="plotly_white")
        st.plotly_chart(f3)
        st.caption("Attention shows where the model looked, not proof of cause. Near-flat bars mean the model found no strong pattern.")

# ------------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Does the reliability filter help? (test period, 5 stocks pooled)")
    k = int(trade_mask.sum()); n = len(final)
    pval, rng95 = random_pvalue(correct, trade_mask)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy, all days", f"{correct.mean():.1%}")
    m2.metric("Accuracy, TRADE days", f"{correct[trade_mask].mean():.1%}" if k else "n/a")
    m3.metric("Accuracy, DON'T TRADE days", f"{correct[~trade_mask].mean():.1%}" if k < n else "n/a")
    m4.metric("Coverage (days traded)", f"{k / n:.1%}")
    if pval is not None:
        st.write(f"Random subsets of the same size reach {rng95[0]:.1%} to {rng95[1]:.1%} (95% range). "
                 f"Share of random subsets at least as accurate as the TRADE days: **{pval:.3f}**. "
                 + ("The filter picks better days than chance." if pval < 0.05 else "That is not distinguishable from random selection."))
    bars = go.Figure(go.Bar(x=["All days", "TRADE days", "DON'T TRADE days"],
                            y=[correct.mean(), correct[trade_mask].mean() if k else 0, correct[~trade_mask].mean() if k < n else 0],
                            marker_color=["#6B7280", GREEN, RED]))
    bars.add_hline(y=0.5, line_dash="dash", line_color="black"); bars.update_yaxes(range=[0.4, 0.6], title="Accuracy")
    bars.update_layout(height=320, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(bars)
    st.subheader("All models, test accuracy")
    mt = model_table()
    if len(mt):
        st.dataframe(mt, hide_index=True)
    st.caption("Move the tau slider in the sidebar to see how coverage and accuracy change. With about 3,400 test days, "
               "differences of a few points are within noise (roughly +/-1.7 points for all days, wider for smaller subsets).")
