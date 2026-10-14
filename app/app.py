"""Reliability-Aware Stock Prediction: Streamlit app.
Run from the repo root:  streamlit run app/app.py
Reads: data/raw/<ticker>.csv, data/predictions/final_test_with_reliability.csv (reliability module),
       data/predictions/<model>.csv and attn_alpha_test.npy / attn_beta_test.npy (optional)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.prep import add_features, TICKERS
from src import risk

st.set_page_config(page_title="Reliability-Aware Stock Prediction", layout="wide")

PRED = ROOT / "data" / "predictions"
MODELS = {"LR": "LR", "SVM": "SVM", "RF": "RF", "MLP": "MLP", "lstm": "LSTM", "gru": "GRU", "attn_gru": "Attention-GRU"}

# Professional color palette (no green/red for direction signaling)
COLORS = {
    "primary": "#1E293B",
    "secondary": "#64748B",
    "info": "#2563EB",
    "positive": "#059669",
    "negative": "#DC2626",
    "warning": "#D97706",
    "bg": "#F8FAFC",
    "border": "#E2E8F0",
    "up": "#2563EB",
    "down": "#F59E0B",
    "sma20": "#F59E0B",
    "sma50": "#7C3AED",
    "bb_fill": "rgba(37,99,235,0.08)",
    "rsi": "#2563EB",
    "macd": "#2563EB",
    "macd_sig": "#F59E0B",
    "macd_hist_pos": "#059669",
    "macd_hist_neg": "#DC2626",
    "attention_feat": "#2563EB",
    "attention_temp": "#7C3AED",
    "heatmap": "YlOrRd",
}

GREEN = COLORS["positive"]
RED = COLORS["negative"]
BLUE = COLORS["info"]

NEEDED = ["date", "stock", "p_up", "pred_label", "true_label", "calibrated_p_up", "uncertainty",
          "vol_20", "recent_acc", "reliability_score", "TRADE", "is_correct", "position_size"]

HONEST_DISCLAIMER = """
**⚠️ IMPORTANT LIMITATIONS — READ BEFORE USE**

1. **No Predictive Edge**: All 7 models achieve 47.8–49.8% test accuracy vs 48.6% 
   always-UP baseline. This is statistically indistinguishable from random guessing.

2. **Reliability Filter Not Validated**: The reliability filter (top 30% by score) 
   shows p=0.85 vs random selection — it does NOT reliably identify better days.

3. **Backtest is In-Sample**: The tau threshold was chosen on validation data; 
   test performance reflects that single choice, not a robust strategy.

4. **Transaction Costs**: 0.1% per side (0.2% round-trip) modeled; real costs 
   include slippage, spread, impact — likely higher.

5. **Survivorship Bias**: Only 5 large-cap NSE stocks; no delisted/failed companies.

6. **No Risk Management**: No stop-losses, position limits beyond max_position, 
   or correlation controls.

**This tool is for RESEARCH AND EDUCATION ONLY. It does not constitute 
financial advice. Past performance does not predict future results.**
"""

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
    df["vol_pct"] = vol.expanding(min_periods=60).apply(lambda a: (a <= a[-1]).mean(), raw=True)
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
    if a.exists():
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

@st.cache_data
def load_features():
    """Load processed features for backtest."""
    features = pd.read_csv(ROOT / "data" / "processed" / "features.csv", index_col=0, parse_dates=True)
    features["date"] = pd.to_datetime(features.index)
    return features

@st.cache_data
def load_backtest_results(
    cost_per_trade: float,
    max_position: float,
    target_vol: float,
    use_position_size: bool = True,
):
    """Run detailed backtest and cache results."""
    test_res = load_final()
    if test_res is None:
        return None
    features = load_features()
    return risk.run_backtest_detailed(
        test_res=test_res,
        features=features,
        cost_per_trade=cost_per_trade,
        max_position=max_position,
        target_vol=target_vol,
        use_position_size=use_position_size,
    )


def render_disclaimer():
    """Render the honest disclaimer banner."""
    st.markdown(
        f"<div style='background:{COLORS['warning']}15; border:1px solid {COLORS['warning']}; "
        f"border-radius:8px; padding:12px; margin-bottom:16px; font-size:13px; line-height:1.6;'>"
        f"{HONEST_DISCLAIMER}</div>",
        unsafe_allow_html=True
    )


def render_position_sizing_card(row, params):
    """Render the position sizing card (replaces binary TRADE/DON'T TRADE banner)."""
    rel = float(row["reliability_score"])
    unc = float(row["uncertainty"])
    vol_20 = float(row["vol_20"])
    pred_prob = float(row["calibrated_p_up"])
    pos_size = float(row.get("position_size", 0.0))
    max_pos = params["max_position"]
    target_vol = params["target_vol"]
    kelly_frac = params["kelly_fraction"]
    
    # Compute components for display
    base_size = rel * max_pos
    
    uncertainty_cap = 0.20
    unc_penalty = min(1.0, unc / uncertainty_cap)
    base_after_unc = base_size * (1.0 - 0.5 * unc_penalty)
    
    ann_vol = vol_20 * np.sqrt(252) if vol_20 > 0 else 0
    vol_scalar = min(1.5, target_vol / ann_vol) if ann_vol > 0 else 1.0
    base_after_vol = base_after_unc * vol_scalar
    
    edge = pred_prob - 0.5
    kelly = max(0.0, 2.0 * edge) * kelly_frac * max_pos
    
    st.markdown(
        f"""
        <div style='background:{COLORS["bg"]}; border:1px solid {COLORS["border"]}; 
                    border-radius:10px; padding:16px; margin-bottom:16px;'>
            <div style='font-size:14px; color:{COLORS["secondary"]}; margin-bottom:8px;'>
                POSITION SIZING INPUTS
            </div>
            <table style='width:100%; font-size:13px; border-collapse:collapse;'>
                <tr>
                    <td style='padding:4px 0; color:{COLORS["secondary"]};'>Suggested Exposure</td>
                    <td style='padding:4px 0; text-align:right; font-weight:600; color:{COLORS["primary"]};'>{pos_size:.1%}</td>
                </tr>
                <tr>
                    <td style='padding:4px 0; color:{COLORS["secondary"]};'>Reliability Score</td>
                    <td style='padding:4px 0; text-align:right; font-weight:600;'>{rel:.3f}</td>
                </tr>
                <tr>
                    <td style='padding:4px 0; color:{COLORS["secondary"]};'>Uncertainty Penalty</td>
                    <td style='padding:4px 0; text-align:right; font-weight:600; color:{COLORS["negative"]};'>{-0.5*unc_penalty*100:.0f}%</td>
                </tr>
                <tr>
                    <td style='padding:4px 0; color:{COLORS["secondary"]};'>Vol Target Scaling</td>
                    <td style='padding:4px 0; text-align:right; font-weight:600;'>{vol_scalar:.2f}x</td>
                </tr>
                <tr style='border-top:1px solid {COLORS["border"]};'>
                    <td style='padding:8px 0 4px 0; color:{COLORS["secondary"]};'>Max Position</td>
                    <td style='padding:8px 0 4px 0; text-align:right; font-weight:600;'>{max_pos:.0%}</td>
                </tr>
                <tr>
                    <td style='padding:4px 0; color:{COLORS["secondary"]};'>Kelly (ref)</td>
                    <td style='padding:4px 0; text-align:right; font-weight:600;'>{kelly:.1%}</td>
                </tr>
            </table>
        </div>
        """,
        unsafe_allow_html=True
    )

# --------------------------------------------------------------------- checks
final = load_final()
if final is None:
    st.error("data/predictions/final_test_with_reliability.csv not found. Run:  python src/reliability.py"); st.stop()
missing = [c for c in NEEDED if c not in final.columns]
if missing:
    st.error(f"final_test_with_reliability.csv is missing columns: {missing}"); st.stop()

# --------------------------------------------------------------------- sidebar
st.sidebar.header("Controls")

# Stock & date selection
stock = st.sidebar.selectbox("Select stock", sorted(final["stock"].unique()))
sp = final[final["stock"] == stock]
dates = sp["date"].dt.date.tolist()
sel = st.sidebar.selectbox("Prediction date (test period)", dates, index=len(dates) - 1)

# Reliability threshold
lo, hi = float(final["reliability_score"].min()), float(final["reliability_score"].max())
traded_scores = final.loc[final["TRADE"] == 1, "reliability_score"]
tau0 = float(np.floor((traded_scores.min() if len(traded_scores) else final["reliability_score"].median()) * 1000) / 1000)
tau = st.sidebar.slider("Reliability threshold (tau)", round(lo - 0.01, 3), round(hi + 0.01, 3),
                        min(max(tau0, round(lo - 0.01, 3)), round(hi + 0.01, 3)), 0.001, format="%.3f")

# Chart window
window = st.sidebar.slider("History window (days)", 30, 250, 90, 10)

st.sidebar.divider()

# Position sizing parameters
st.sidebar.subheader("Position Sizing")
max_position = st.sidebar.slider("Max position per stock", 0.05, 0.50, 0.20, 0.01, format="%.0%")
target_vol = st.sidebar.slider("Target annual volatility", 0.05, 0.30, 0.15, 0.01, format="%.0%")
kelly_fraction = st.sidebar.slider("Kelly fraction", 0.0, 0.5, 0.25, 0.05, format="%.0%")
cost_per_trade = st.sidebar.slider("Cost per trade (per side)", 0.0, 0.005, 0.001, 0.0005, format="%.4f")

st.sidebar.divider()
st.sidebar.caption(f"Default tau = threshold chosen by reliability module ({tau0:.3f}).")
st.sidebar.caption("For education only. Not financial advice.")

# --------------------------------------------------------------- computations
pr = indicators(stock)
ts = pd.Timestamp(sel)
row = sp[sp["date"] == ts].iloc[0]

p_up = float(row["p_up"])
direction = "UP" if int(row["pred_label"]) == 1 else "DOWN"
confidence = max(p_up, 1 - p_up)
rel = float(row["reliability_score"])
actual = "UP" if int(row["true_label"]) == 1 else "DOWN"
vol_pct = float(pr.loc[ts, "vol_pct"]) if ts in pr.index else float("nan")

# Position sizing parameters for use in tabs
pos_params = {
    "max_position": max_position,
    "target_vol": target_vol,
    "kelly_fraction": kelly_fraction,
    "cost_per_trade": cost_per_trade,
}

st.title("Reliability-Aware Stock Prediction")
st.caption(f"{stock} | Attention-GRU | Direction → Confidence → Reliability → Position Size")

# 4-tab structure
tab_dashboard, tab_single, tab_pnl, tab_diagnostics = st.tabs([
    "Dashboard", "Single Stock", "P&L Analysis", "Model Diagnostics"
])

# ------------------------------------------------------------------- Tab 1: Portfolio Dashboard
with tab_dashboard:
    render_disclaimer()
    st.subheader("Portfolio Overview — All 5 Stocks")
    
    # Latest data for each stock
    latest = final.sort_values("date").groupby("stock").tail(1).reset_index(drop=True)
    
    # Portfolio metrics row
    col1, col2, col3, col4 = st.columns(4)
    total_exposure = latest["position_size"].sum()
    avg_reliability = latest["reliability_score"].mean()
    total_positions = (latest["position_size"] > 0).sum()
    portfolio_vol = latest["vol_20"].mean() * np.sqrt(252) if latest["vol_20"].mean() > 0 else 0
    
    col1.metric("Total Exposure", f"{total_exposure:.1%}", help="Sum of position sizes across all stocks")
    col2.metric("Avg Reliability", f"{avg_reliability:.3f}", help="Mean reliability score across stocks")
    col3.metric("Active Positions", f"{int(total_positions)} / 5", help="Stocks with non-zero position")
    col4.metric("Avg Ann. Vol", f"{portfolio_vol:.1%}", help="Average 20-day realized volatility (annualized)")
    
    # Stock grid
    st.markdown("### Stock Cards")
    cols = st.columns(5)
    for idx, (_, row) in enumerate(latest.iterrows()):
        with cols[idx]:
            pos = row["position_size"]
            rel = row["reliability_score"]
            unc = row["uncertainty"]
            pred = "UP" if row["pred_label"] == 1 else "DOWN"
            vol = row["vol_20"]
            
            st.markdown(
                f"""
                <div style='background:{COLORS["bg"]}; border:1px solid {COLORS["border"]}; 
                            border-radius:10px; padding:12px; height:280px;'>
                    <div style='font-size:16px; font-weight:700; color:{COLORS["primary"]}; margin-bottom:4px;'>
                        {row["stock"]}
                    </div>
                    <div style='font-size:12px; color:{COLORS["secondary"]}; margin-bottom:8px;'>
                        {row["date"].strftime("%Y-%m-%d")}
                    </div>
                    <table style='width:100%; font-size:12px; border-collapse:collapse;'>
                        <tr>
                            <td style='padding:2px 0; color:{COLORS["secondary"]};'>Exposure</td>
                            <td style='padding:2px 0; text-align:right; font-weight:700; color:{COLORS["info"]};'>{pos:.1%}</td>
                        </tr>
                        <tr>
                            <td style='padding:2px 0; color:{COLORS["secondary"]};'>Reliability</td>
                            <td style='padding:2px 0; text-align:right; font-weight:600;'>{rel:.3f}</td>
                        </tr>
                        <tr>
                            <td style='padding:2px 0; color:{COLORS["secondary"]};'>Uncertainty</td>
                            <td style='padding:2px 0; text-align:right; font-weight:600; color:{COLORS["negative"]};'>{unc:.3f}</td>
                        </tr>
                        <tr>
                            <td style='padding:2px 0; color:{COLORS["secondary"]};'>Prediction</td>
                            <td style='padding:2px 0; text-align:right; font-weight:600;'>{pred}</td>
                        </tr>
                        <tr>
                            <td style='padding:2px 0; color:{COLORS["secondary"]};'>Ann. Vol</td>
                            <td style='padding:2px 0; text-align:right; font-weight:600;'>{vol*np.sqrt(252):.1%}</td>
                        </tr>
                    </table>
                </div>
                """,
                unsafe_allow_html=True
            )
    
    # Reliability heatmap
    st.markdown("### Reliability Scores — Recent History")
    recent_days = 20
    recent = final.sort_values("date").groupby("stock").tail(recent_days)
    heatmap_data = recent.pivot(index="date", columns="stock", values="reliability_score")
    
    fig_hm = go.Figure(go.Heatmap(
        z=heatmap_data.values,
        x=heatmap_data.columns,
        y=[d.strftime("%m-%d") for d in heatmap_data.index],
        colorscale=COLORS["heatmap"],
        zmin=0, zmax=1,
        colorbar=dict(title="Reliability", thickness=10, len=0.5),
        hovertemplate="Date: %{y}<br>Stock: %{x}<br>Score: %{z:.3f}<extra></extra>"
    ))
    fig_hm.update_layout(
        height=350, margin=dict(l=10, r=10, t=10, b=10),
        template="plotly_white", xaxis_title="", yaxis_title=""
    )
    st.plotly_chart(fig_hm, use_container_width=True)
    
    # Risk budget view
    st.markdown("### Risk Budget Allocation")
    risk_budget = latest[["stock", "position_size", "reliability_score"]].copy()
    risk_budget["pct_of_exposure"] = risk_budget["position_size"] / risk_budget["position_size"].sum() * 100
    risk_budget = risk_budget.sort_values("position_size", ascending=False)
    
    fig_rb = go.Figure(go.Bar(
        x=risk_budget["stock"],
        y=risk_budget["position_size"],
        marker_color=COLORS["info"],
        text=[f"{v:.1%}" for v in risk_budget["position_size"]],
        textposition="auto",
        hovertemplate="Stock: %{x}<br>Position: %{y:.1%}<br>Reliability: %{customdata:.3f}<extra></extra>",
        customdata=risk_budget["reliability_score"]
    ))
    fig_rb.update_layout(
        height=280, margin=dict(l=10, r=10, t=10, b=10),
        template="plotly_white", yaxis_title="Position Size", xaxis_title="",
        yaxis_tickformat=".0%"
    )
    st.plotly_chart(fig_rb, use_container_width=True)
    
    st.caption("Position sizes are computed from reliability score, uncertainty penalty, volatility targeting, and Kelly reference. "
               "Max position per stock capped at sidebar setting.")

# ------------------------------------------------------------------- Tab 2: Single Stock Detail
with tab_single:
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
        
        # Position sizing card (replaces binary banner)
        render_position_sizing_card(row, pos_params)
        
        # Reliability gauge (neutral colors)
        gl, gh = lo - 0.02, hi + 0.02
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=rel, number=dict(valueformat=".3f"), title=dict(text="Reliability score"),
            gauge=dict(axis=dict(range=[gl, gh]), bar=dict(color=COLORS["info"]),
                       steps=[dict(range=[gl, max(min(tau, gh), gl)], color="#FECACA"), dict(range=[max(min(tau, gh), gl), gh], color="#BBF7D0")],
                       threshold=dict(line=dict(color="black", width=3), value=tau))))
        gauge.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(gauge)
        
        st.markdown("**Why this exposure?**")
        unc_med = float(final["uncertainty"].median())
        st.markdown(f"- Model says **{direction}** with **{confidence * 100:.1f}%** probability.\n"
                    f"- Disagreement across 7 models: **{row['uncertainty']:.3f}** "
                    f"({'higher' if row['uncertainty'] > unc_med else 'lower'} than median {unc_med:.3f}).\n"
                    f"- Volatility at **{vol_pct * 100:.0f}th percentile** of history "
                    f"({'calm' if vol_pct < 0.4 else 'turbulent' if vol_pct > 0.7 else 'normal'}).\n"
                    f"- Recent accuracy (20-day): **{row['recent_acc'] * 100:.0f}%**.\n"
                    f"- Reliability score **{rel:.3f}** vs threshold **{tau:.3f}**.")
        st.caption(f"Next day actual: **{actual}** ({'correct' if actual == direction else 'wrong'}).")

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

# ------------------------------------------------------------------- Tab 3: P&L Analysis
with tab_pnl:
    render_disclaimer()
    st.subheader("Backtest Results — Test Period")
    
    bt_results = load_backtest_results(
        cost_per_trade=cost_per_trade,
        max_position=max_position,
        target_vol=target_vol,
        use_position_size=True,
    )
    
    if bt_results is None:
        st.error("Could not run backtest. Ensure final_test_with_reliability.csv exists.")
    else:
        daily = bt_results["daily_returns"]
        metrics = bt_results["risk_metrics"]
        equity = bt_results["equity_curves"]
        
        # Equity curves
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=daily["date"], y=equity["strategy"], name="Strategy (Net)", line=dict(color=COLORS["info"], width=2)))
        fig_eq.add_trace(go.Scatter(x=daily["date"], y=equity["bnh"], name="Buy & Hold", line=dict(color=COLORS["secondary"], width=2, dash="dash")))
        fig_eq.add_trace(go.Scatter(x=daily["date"], y=equity["ew"], name="Equal Weight", line=dict(color=COLORS["warning"], width=2, dash="dot")))
        fig_eq.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white",
                             legend=dict(orientation="h", y=1.02), yaxis_title="Cumulative Return", xaxis_title="")
        st.plotly_chart(fig_eq, use_container_width=True)
        
        # Risk metrics table
        st.markdown("### Risk Metrics Comparison")
        metric_names = [
            ("Total Return", "total_return", "{:.1%}"),
            ("Annualized Return", "annual_return", "{:.1%}"),
            ("Annualized Vol", "annual_vol", "{:.1%}"),
            ("Sharpe Ratio", "sharpe", "{:.2f}"),
            ("Sortino Ratio", "sortino", "{:.2f}"),
            ("Max Drawdown", "max_drawdown", "{:.1%}"),
            ("Calmar Ratio", "calmar", "{:.2f}"),
            ("Win Rate", "win_rate", "{:.1%}"),
            ("Profit Factor", "profit_factor", "{:.2f}"),
            ("Avg Win", "avg_win", "{:.3f}"),
            ("Avg Loss", "avg_loss", "{:.3f}"),
        ]
        
        rows = []
        for label, key, fmt in metric_names:
            rows.append({
                "Metric": label,
                "Strategy": fmt.format(metrics["strategy"].get(key, 0)),
                "Buy & Hold": fmt.format(metrics["bnh"].get(key, 0)),
                "Equal Weight": fmt.format(metrics["ew"].get(key, 0)),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        
        # Turnover chart
        st.markdown("### Daily Turnover")
        turnover = bt_results["turnover_series"].reset_index()
        turnover.columns = ["date", "turnover"]
        fig_to = go.Figure(go.Bar(x=turnover["date"], y=turnover["turnover"], marker_color=COLORS["info"], opacity=0.7))
        fig_to.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", yaxis_title="Turnover", xaxis_title="")
        st.plotly_chart(fig_to, use_container_width=True)
        
        # Per-stock breakdown
        st.markdown("### Per-Stock Performance")
        per_stock = bt_results["per_stock"]
        stock_rows = []
        for stock, data in per_stock.items():
            m = data["metrics"]
            stock_rows.append({
                "Stock": stock,
                "Total Return": f"{m.get('total_return', 0):.1%}",
                "Ann. Return": f"{m.get('annual_return', 0):.1%}",
                "Sharpe": f"{m.get('sharpe', 0):.2f}",
                "Max DD": f"{m.get('max_drawdown', 0):.1%}",
                "Win Rate": f"{m.get('win_rate', 0):.1%}",
                "Total Trades": data["total_trades"],
                "Avg Position": f"{data['avg_position']:.1%}",
                "Max Position": f"{data['max_position']:.1%}",
            })
        st.dataframe(pd.DataFrame(stock_rows), hide_index=True, use_container_width=True)
        
        # Rolling Sharpe
        st.markdown("### Rolling 60-Day Sharpe Ratio")
        daily_sorted = daily.sort_values("date").reset_index(drop=True)
        daily_sorted["rolling_sharpe"] = daily_sorted["strategy_ret"].rolling(60, min_periods=20).apply(
            lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0
        )
        fig_rs = go.Figure(go.Scatter(x=daily_sorted["date"], y=daily_sorted["rolling_sharpe"], line=dict(color=COLORS["info"], width=1.5)))
        fig_rs.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_rs.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", yaxis_title="Sharpe", xaxis_title="")
        st.plotly_chart(fig_rs, use_container_width=True)
        
        # Gross vs Net returns
        st.markdown("### Cost Impact: Gross vs Net Returns")
        fig_gn = go.Figure()
        fig_gn.add_trace(go.Scatter(x=daily["date"], y=(1 + daily["gross_ret"]).cumprod(), name="Gross", line=dict(color=COLORS["positive"], width=2)))
        fig_gn.add_trace(go.Scatter(x=daily["date"], y=(1 + daily["strategy_ret"]).cumprod(), name="Net (after costs)", line=dict(color=COLORS["info"], width=2)))
        fig_gn.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white",
                             legend=dict(orientation="h", y=1.02), yaxis_title="Cumulative Return", xaxis_title="")
        st.plotly_chart(fig_gn, use_container_width=True)

# ------------------------------------------------------------------- Tab 4: Model Diagnostics
with tab_diagnostics:
    render_disclaimer()
    st.subheader("Model Diagnostics — Test Period")
    
    # Calibration plot
    st.markdown("### Calibration Plot (Reliability Diagram)")
    test_data = final[final["split"] == "test"].copy()
    test_data["bin"] = pd.cut(test_data["calibrated_p_up"], bins=10, labels=False)
    cal_data = test_data.groupby("bin").agg(
        mean_pred=("calibrated_p_up", "mean"),
        actual_freq=("true_label", "mean"),
        count=("true_label", "count")
    ).reset_index()
    
    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(color="gray", dash="dash")))
    fig_cal.add_trace(go.Scatter(x=cal_data["mean_pred"], y=cal_data["actual_freq"], mode="markers+lines",
                                 name="Model", marker=dict(size=10, color=COLORS["info"]),
                                 error_y=dict(type="data", array=1.96 * np.sqrt(cal_data["actual_freq"] * (1 - cal_data["actual_freq"]) / cal_data["count"]), visible=True)))
    fig_cal.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white",
                          xaxis_title="Mean Predicted Probability", yaxis_title="Actual Frequency")
    st.plotly_chart(fig_cal, use_container_width=True)
    
    # Uncertainty vs Accuracy
    st.markdown("### Uncertainty vs Accuracy")
    test_data["unc_bin"] = pd.qcut(test_data["uncertainty"], q=5, labels=False, duplicates="drop")
    unc_acc = test_data.groupby("unc_bin").agg(
        mean_unc=("uncertainty", "mean"),
        accuracy=("is_correct", "mean"),
        count=("is_correct", "count")
    ).reset_index()
    
    fig_ua = go.Figure(go.Scatter(x=unc_acc["mean_unc"], y=unc_acc["accuracy"], mode="markers+lines",
                                   marker=dict(size=12, color=COLORS["info"]),
                                   text=[f"n={c}" for c in unc_acc["count"]], textposition="top center"))
    fig_ua.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white",
                         xaxis_title="Model Uncertainty (std across 7 models)", yaxis_title="Accuracy")
    st.plotly_chart(fig_ua, use_container_width=True)
    
    # Feature attention stability over time
    st.markdown("### Feature Attention Stability (Attention-GRU)")
    alpha, beta = load_attention()
    if alpha is not None:
        test_attn = final[final["split"] == "test"].dropna(subset=["att_row"])
        if len(test_attn) > 0:
            fnames = feature_names()
            monthly_attn = []
            test_attn = test_attn.copy()
            test_attn["month"] = test_attn["date"].dt.to_period("M")
            for month, group in test_attn.groupby("month"):
                idxs = group["att_row"].astype(int).values
                if len(idxs) > 0:
                    monthly_attn.append({"month": str(month), "attention": alpha[idxs].mean(axis=(0, 1))})
            
            if monthly_attn:
                attn_df = pd.DataFrame([{**{"month": m["month"]}, **dict(zip(fnames, m["attention"]))} for m in monthly_attn])
                fig_fa = go.Figure()
                for feat in fnames:
                    fig_fa.add_trace(go.Scatter(x=attn_df["month"], y=attn_df[feat], mode="lines", name=feat, line=dict(width=1)))
                fig_fa.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white",
                                     xaxis_title="Month", yaxis_title="Mean Attention Weight", showlegend=False)
                st.plotly_chart(fig_fa, use_container_width=True)
                st.caption("Lines show how feature importance evolves over time. Stable patterns suggest robust features.")
            else:
                st.info("Not enough attention data for monthly aggregation.")
        else:
            st.info("No attention data available for test period.")
    else:
        st.info("Attention files not found. Run train_attn.py to generate.")
    
    # Regime performance
    st.markdown("### Performance by Market Regime")
    test_data = final[final["split"] == "test"].copy()
    test_data["vol_regime"] = pd.qcut(test_data["vol_20"], q=3, labels=["Low Vol", "Med Vol", "High Vol"], duplicates="drop")
    test_data["trend_regime"] = pd.qcut(test_data["recent_acc"], q=3, labels=["Downtrend", "Neutral", "Uptrend"], duplicates="drop")
    
    col1, col2 = st.columns(2)
    with col1:
        vol_perf = test_data.groupby("vol_regime").agg(acc=("is_correct", "mean"), n=("is_correct", "count")).reset_index()
        fig_vp = go.Figure(go.Bar(x=vol_perf["vol_regime"], y=vol_perf["acc"], marker_color=COLORS["info"],
                                   text=[f"{a:.1%} (n={int(n)})" for a, n in zip(vol_perf["acc"], vol_perf["n"])],
                                   textposition="auto"))
        fig_vp.add_hline(y=0.5, line_dash="dash", line_color="gray")
        fig_vp.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white", title="Accuracy by Volatility Regime", yaxis_range=[0.4, 0.6])
        st.plotly_chart(fig_vp, use_container_width=True)
    
    with col2:
        trend_perf = test_data.groupby("trend_regime").agg(acc=("is_correct", "mean"), n=("is_correct", "count")).reset_index()
        fig_tp = go.Figure(go.Bar(x=trend_perf["trend_regime"], y=trend_perf["acc"], marker_color=COLORS["info"],
                                   text=[f"{a:.1%} (n={int(n)})" for a, n in zip(trend_perf["acc"], trend_perf["n"])],
                                   textposition="auto"))
        fig_tp.add_hline(y=0.5, line_dash="dash", line_color="gray")
        fig_tp.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white", title="Accuracy by Trend Regime", yaxis_range=[0.4, 0.6])
        st.plotly_chart(fig_tp, use_container_width=True)
    
    # Model disagreement heatmap
    st.markdown("### Model Disagreement Heatmap")
    models = ["LR", "SVM", "RF", "MLP", "lstm", "gru", "attn_gru"]
    preds = {}
    for m in models:
        p = PRED / f"{m}.csv"
        if p.exists():
            d = pd.read_csv(p, parse_dates=["date"])
            d = d[d["split"] == "test"].sort_values(["stock", "date"])
            preds[m] = d.set_index(["stock", "date"])["p_up"]
    
    if preds:
        pred_df = pd.DataFrame(preds)
        pred_df["disagreement"] = pred_df.std(axis=1)
        disagreement_pivot = pred_df["disagreement"].unstack(level=0)
        if len(disagreement_pivot) > 50:
            disagreement_pivot = disagreement_pivot.iloc[-50:]  # Last 50 days
        
        fig_md = go.Figure(go.Heatmap(
            z=disagreement_pivot.values.T,
            x=[d.strftime("%m-%d") for d in disagreement_pivot.index],
            y=[MODELS.get(m, m) for m in disagreement_pivot.columns],
            colorscale="YlOrRd",
            colorbar=dict(title="Std Dev"),
            hovertemplate="Date: %{x}<br>Model: %{y}<br>Disagreement: %{z:.3f}<extra></extra>"
        ))
        fig_md.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", xaxis_title="Date", yaxis_title="")
        st.plotly_chart(fig_md, use_container_width=True)
    
    # Reliability score distribution
    st.markdown("### Reliability Score Distribution")
    test_rel = final[final["split"] == "test"]["reliability_score"]
    val_rel = final[final["split"] == "val"]["reliability_score"]
    
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(x=val_rel, name="Validation", opacity=0.6, marker_color=COLORS["secondary"], nbinsx=30))
    fig_dist.add_trace(go.Histogram(x=test_rel, name="Test", opacity=0.6, marker_color=COLORS["info"], nbinsx=30))
    fig_dist.add_vline(x=tau, line_dash="dash", line_color=COLORS["warning"], annotation_text=f"tau={tau:.3f}")
    fig_dist.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", barmode="overlay",
                           xaxis_title="Reliability Score", yaxis_title="Count")
    st.plotly_chart(fig_dist, use_container_width=True)
    
    st.caption("Reliability scores should be well-calibrated (similar distribution in val/test). "
               "If test shifts left, the meta-model is overfitting.")
