"""Reliability-Aware Stock Prediction: Streamlit app.
Run from the repo root:  streamlit run app/app.py
Reads: data/raw/<ticker>.csv, data/predictions/final_test_with_reliability.csv (reliability module),
       data/predictions/<model>.csv and attn_alpha_test.npy / attn_beta_test.npy (optional)."""
import sys
import os
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.prep import add_features, TICKERS
from src import risk
from src.settings import load_config
from src.fundamentals import get_company_profile, get_fundamentals, compute_company_metrics
from src.assistant import (
    answer, get_supported_question_examples,
    WebEvidence, retrieve_web_evidence, WebCache, get_cache
)

BACKTEST_CONFIG = load_config("backtest")
RELIABILITY_CONFIG = load_config("reliability")


def format_metric_value(value, unit):
    """Format metric value for display."""
    if value is None:
        return "N/A"
    if unit == "%":
        return f"{value:.2%}"
    elif unit == "x":
        return f"{value:.2f}x"
    elif unit == "flag":
        return "Improving" if value > 0.5 else "Declining"
    elif unit == "crore":
        if abs(value) >= 100:
            return f"₹{value/100:.2f} lakh cr"
        return f"₹{value:.2f} cr"
    elif unit == "lakh":
        return f"₹{value:.2f} lakh"
    elif unit == "rupee":
        return f"₹{value:,.0f}"
    else:
        return f"{value:,.2f} {unit}"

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

GREEN = COLORS["info"]
RED = COLORS["warning"]
BLUE = COLORS["info"]

NEEDED = ["date", "stock", "p_up", "pred_label", "true_label", "calibrated_p_up", "uncertainty",
          "vol_20", "recent_acc", "reliability_score", "TRADE", "is_correct", "position_size"]

HONEST_DISCLAIMER = """
**Important limitations**

- The bundled direction models have shown no reliable predictive advantage in the available historical holdout. The reliability filter has not demonstrated a statistically dependable improvement; see `reports/results.json` for the regenerated metrics and uncertainty intervals.
- This is one historical holdout, not purged nested walk-forward evidence or a live forward record. The included backtest uses next-session close-to-close returns, not executable next-open prices.
- The dataset covers five current NSE stocks and is subject to survivorship bias. Position sizing is experimental and omits correlation controls, market impact, and a complete execution model.

**Research and education only. Not financial advice. No buy/sell instruction is provided. Past performance does not predict future results.**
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
def random_pvalue(correct, selected, draws=3000):
    """Exploratory row-wise comparison to random subsets of the same size."""
    k, n = int(selected.sum()), len(correct)
    if k == 0 or k == n:
        return None, None
    rng = np.random.default_rng(0)
    rand = np.array([correct[rng.choice(n, k, replace=False)].mean() for _ in range(draws)])
    return float((rand >= correct[selected].mean()).mean()), (float(np.percentile(rand, 2.5)), float(np.percentile(rand, 97.5)))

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
    kelly_fraction: float,
    use_position_size: bool = True,
):
    """Run detailed backtest and cache results."""
    test_res = load_final()
    if test_res is None:
        return None
    if "split" in test_res.columns:
        test_res = test_res[test_res["split"] == "test"].copy()
    test_res["position_size"] = test_res.apply(
        lambda r: risk.compute_position_size(
            r["reliability_score"], r["uncertainty"], r["vol_20"], r["calibrated_p_up"],
            max_position=max_position, target_vol=target_vol, kelly_fraction=kelly_fraction,
            uncertainty_cap=RELIABILITY_CONFIG["uncertainty_cap"],
        ),
        axis=1,
    )
    features = load_features()
    return risk.run_backtest_detailed(
        test_res=test_res,
        features=features,
        cost_per_trade=cost_per_trade,
        max_position=max_position,
        target_vol=target_vol,
        max_gross_exposure=BACKTEST_CONFIG["max_gross_exposure"],
        use_position_size=use_position_size,
    )


def render_disclaimer():
    """Render the honest disclaimer banner."""
    st.warning(HONEST_DISCLAIMER, icon="⚠️")


def render_position_sizing_card(row, params):
    """Render a hypothetical exposure-sizing breakdown."""
    rel = float(row["reliability_score"])
    unc = float(row["uncertainty"])
    vol_20 = float(row["vol_20"])
    pred_prob = float(row["calibrated_p_up"])
    max_pos = params["max_position"]
    target_vol = params["target_vol"]
    kelly_frac = params["kelly_fraction"]
    pos_size = risk.compute_position_size(
        rel, unc, vol_20, pred_prob,
        max_position=max_pos, target_vol=target_vol, kelly_fraction=kelly_frac,
        uncertainty_cap=RELIABILITY_CONFIG["uncertainty_cap"],
    )
    
    # Compute components for display
    base_size = rel * max_pos
    
    uncertainty_cap = RELIABILITY_CONFIG["uncertainty_cap"]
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
tau0 = 0.5
tau = st.sidebar.slider("Reliability threshold (tau)", round(lo - 0.01, 3), round(hi + 0.01, 3),
                        min(max(tau0, round(lo - 0.01, 3)), round(hi + 0.01, 3)), 0.001)

# Chart window
window = st.sidebar.slider("History window (days)", 30, 250, 90, 10)

st.sidebar.divider()

# Position sizing parameters
st.sidebar.subheader("Position Sizing")
max_position = st.sidebar.slider("Max position per stock", 0.05, 0.50, float(BACKTEST_CONFIG["max_position"]), 0.01)
target_vol = st.sidebar.slider("Target annual volatility", 0.05, 0.30, float(BACKTEST_CONFIG["target_annual_volatility"]), 0.01)
kelly_fraction = st.sidebar.slider("Kelly fraction", 0.0, 0.5, float(BACKTEST_CONFIG["kelly_fraction"]), 0.05)
cost_per_trade = st.sidebar.slider("Cost per 1.0 exposure turnover", 0.0, 0.005, float(BACKTEST_CONFIG["cost_per_trade"]), 0.0005)

st.sidebar.divider()
st.sidebar.caption(f"Default tau = {tau0:.3f} for visualization only; it does not set exposure or establish a validated cutoff.")
st.sidebar.caption("For education only. Not financial advice.")

st.sidebar.divider()

# Web Search Settings
st.sidebar.subheader("🔍 Live Web Search")
enable_web = st.sidebar.checkbox("Enable live web search", value=False, key="enable_web_search")
news_priority = st.sidebar.selectbox(
    "News source priority",
    ["NewsAPI + RSS", "RSS only", "DuckDuckGo only"],
    index=0,
    key="news_priority",
)

# Brave Search API Key
brave_key = st.sidebar.text_input(
    "Brave Search API Key (optional)",
    type="password",
    value=os.getenv("BRAVE_API_KEY", ""),
    key="brave_api_key",
    help="Get free key at brave.com/search/api (2000 requests/month)"
)
if brave_key:
    os.environ["BRAVE_API_KEY"] = brave_key

cache_ttl = st.sidebar.slider("Cache TTL (hours)", 1, 168, 24, key="cache_ttl")

# Cache stats
if st.sidebar.button("Clear Web Cache", key="clear_cache"):
    cache = get_cache()
    cache.clear()
    st.sidebar.success("Cache cleared!")

# --------------------------------------------------------------- computations
pr = indicators(stock)
ts = pd.Timestamp(sel)
row = sp[sp["date"] == ts].iloc[0]

p_up = float(row.get("calibrated_p_up", row["p_up"]))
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
st.caption(f"{stock} | Archived historical test artifact — not live data | Direction → Confidence → Reliability → Hypothetical Exposure")

# 6-tab structure
tab_dashboard, tab_single, tab_pnl, tab_diagnostics, tab_fundamentals, tab_qa = st.tabs([
    "Dashboard", "Single Stock", "P&L Analysis", "Model Diagnostics", "Company Research", "Q&A Assistant"
])

# ------------------------------------------------------------------- Tab 1: Portfolio Dashboard
with tab_dashboard:
    render_disclaimer()
    st.subheader("Portfolio Overview — All Available Stocks")
    
    # Latest data for each stock
    latest = final.sort_values("date").groupby("stock").tail(1).reset_index(drop=True)
    latest["position_size"] = latest.apply(
        lambda r: risk.compute_position_size(
            r["reliability_score"], r["uncertainty"], r["vol_20"], r["calibrated_p_up"],
            max_position=max_position, target_vol=target_vol, kelly_fraction=kelly_fraction,
            uncertainty_cap=RELIABILITY_CONFIG["uncertainty_cap"],
        ),
        axis=1,
    )
    optimized = risk.portfolio_optimizer(
        dict(zip(latest["stock"], latest["position_size"])),
        max_gross=BACKTEST_CONFIG["max_gross_exposure"],
        max_single=max_position,
    )
    latest["position_size"] = latest["stock"].map(optimized)
    
    # Portfolio metrics row
    col1, col2, col3, col4 = st.columns(4)
    total_exposure = latest["position_size"].sum()
    avg_reliability = latest["reliability_score"].mean()
    total_positions = (latest["position_size"] > 0).sum()
    portfolio_vol = latest["vol_20"].mean() * np.sqrt(252) if latest["vol_20"].mean() > 0 else 0
    
    col1.metric("Total Exposure", f"{total_exposure:.1%}", help="Sum of position sizes across all stocks")
    col2.metric("Avg Reliability", f"{avg_reliability:.3f}", help="Mean reliability score across stocks")
    col3.metric("Active Positions", f"{int(total_positions)} / {len(latest)}", help="Stocks with non-zero hypothetical exposure")
    col4.metric("Avg Stock Ann. Vol", f"{portfolio_vol:.1%}", help="Mean per-stock 20-day realized volatility (annualized); not portfolio volatility")
    
    # Stock grid
    st.markdown("### Stock Cards")
    cols = st.columns(min(len(latest), 5))
    for idx, (_, row) in enumerate(latest.iterrows()):
        with cols[idx % len(cols)]:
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
    total_risk_budget = risk_budget["position_size"].sum()
    risk_budget["pct_of_exposure"] = risk_budget["position_size"] / total_risk_budget * 100 if total_risk_budget > 0 else 0.0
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
    render_disclaimer()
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
        st.subheader("Historical test prediction for the next session")
        c1, c2 = st.columns(2)
        c1.metric("Direction", direction); c2.metric("Confidence", f"{confidence * 100:.1f}%")
        
        # Position sizing card (replaces binary banner)
        render_position_sizing_card(row, pos_params)
        
        # Reliability gauge (neutral colors)
        gl, gh = lo - 0.02, hi + 0.02
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=rel, number=dict(valueformat=".3f"), title=dict(text="Reliability score"),
            gauge=dict(axis=dict(range=[gl, gh]), bar=dict(color=COLORS["info"]),
                       steps=[dict(range=[gl, max(min(tau, gh), gl)], color="#E5E7EB"), dict(range=[max(min(tau, gh), gl), gh], color="#DBEAFE")],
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
        st.caption(f"Observed next-session label: **{actual}** ({'correct' if actual == direction else 'wrong'}).")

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
        kelly_fraction=kelly_fraction,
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
            formatted = {
                strategy: fmt.format(metrics[strategy][key]) if metrics[strategy].get(key) is not None else "N/A"
                for strategy in ("strategy", "bnh", "ew")
            }
            rows.append({
                "Metric": label,
                "Strategy": formatted["strategy"],
                "Buy & Hold": formatted["bnh"],
                "Equal Weight": formatted["ew"],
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
                "Position Changes": data["total_trades"],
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

# ------------------------------------------------------------------- Tab 5: Company Research
with tab_fundamentals:
    render_disclaimer()
    st.subheader("Company Fundamentals & Financial Analysis")
    
    # Company selector
    fund_symbol = st.selectbox("Select Company", sorted(final["stock"].unique()), key="fund_symbol")
    profile = get_company_profile(fund_symbol)
    
    # Profile card
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Company", profile.name)
    col2.metric("Sector", profile.sector.title())
    col3.metric("FY End", profile.fy_end)
    col4.metric("Reporting Unit", profile.unit)
    st.caption(f"Last verified: {profile.last_verified} | ISIN: {profile.isin} | Notes: {profile.notes}")
    
    # Load Sample Data button
    if st.button("Load Sample Fundamentals Data (FY2022-2024)", key="load_sample_data"):
        with st.spinner("Loading sample data from public filings..."):
            try:
                from scripts.populate_sample_fundamentals import populate_all
                populate_all()
                st.success("Sample fundamentals data loaded! FY2022-2024 for all 5 companies.")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to load sample data: {e}")
    
    # Period & consolidation controls
    col1, col2 = st.columns(2)
    period_type = col1.radio("Period", ["annual", "quarter"], horizontal=True, key="fund_period")
    consolidated = col2.checkbox("Consolidated", value=True, key="fund_consol")
    
    # Load and display fundamentals
    try:
        df = get_fundamentals(fund_symbol, period=period_type, consolidated=consolidated)
        
        if df.empty:
            st.warning(f"No fundamental data available for {fund_symbol} ({period_type}, {'consolidated' if consolidated else 'standalone'}). Click 'Load Sample Fundamentals Data' above.")
        else:
            # Financial Statements tabs
            stmt_tabs = st.tabs(["Income Statement", "Balance Sheet", "Cash Flow", "Key Metrics"])
            
            # Income Statement
            with stmt_tabs[0]:
                st.markdown("### Income Statement")
                is_metrics = ["revenue", "operating_profit", "profit_after_tax", "earnings_per_share"]
                is_df = df[is_metrics].copy() if all(m in df.columns for m in is_metrics) else pd.DataFrame()
                if not is_df.empty:
                    is_display = is_df.T
                    is_display.columns = [f"FY{int(c)}" for c in is_display.columns]
                    st.dataframe(is_display.style.format("{:,.2f}"), use_container_width=True)
                else:
                    st.info("Income statement metrics not available in parsed data.")
            
            # Balance Sheet
            with stmt_tabs[1]:
                st.markdown("### Balance Sheet")
                bs_metrics = ["total_assets", "total_liabilities", "shareholders_equity", "borrowings", "cash_and_equivalents"]
                bs_df = df[bs_metrics].copy() if all(m in df.columns for m in bs_metrics) else pd.DataFrame()
                if not bs_df.empty:
                    bs_display = bs_df.T
                    bs_display.columns = [f"FY{int(c)}" for c in bs_display.columns]
                    st.dataframe(bs_display.style.format("{:,.2f}"), use_container_width=True)
                else:
                    st.info("Balance sheet metrics not available in parsed data.")
            
            # Cash Flow
            with stmt_tabs[2]:
                st.markdown("### Cash Flow Statement")
                cf_metrics = ["operating_cash_flow", "capital_expenditure", "free_cash_flow"]
                cf_df = df[cf_metrics].copy() if all(m in df.columns for m in cf_metrics) else pd.DataFrame()
                if not cf_df.empty:
                    cf_display = cf_df.T
                    cf_display.columns = [f"FY{int(c)}" for c in cf_display.columns]
                    st.dataframe(cf_display.style.format("{:,.2f}"), use_container_width=True)
                else:
                    st.info("Cash flow metrics not available in parsed data.")
            
            # Key Metrics
            with stmt_tabs[3]:
                st.markdown("### Key Financial Metrics")
                metrics = compute_company_metrics(fund_symbol, period=period_type, consolidated=consolidated)
                
                # Separate bank vs non-bank metrics
                if profile.is_bank:
                    st.markdown("#### Banking-Specific Metrics")
                    bank_metrics = ["net_interest_margin", "gross_npa_ratio", "net_npa_ratio", 
                                   "capital_adequacy_ratio", "casa_ratio"]
                    bank_data = []
                    for m in bank_metrics:
                        if m in metrics and metrics[m].value is not None:
                            bank_data.append({
                                "Metric": metrics[m].name,
                                "Value": format_metric_value(metrics[m].value, metrics[m].unit),
                                "Period": metrics[m].period,
                                "Formula": metrics[m].formula,
                            })
                    if bank_data:
                        st.dataframe(pd.DataFrame(bank_data), use_container_width=True, hide_index=True)
                    else:
                        st.info("Banking metrics not available in parsed data.")
                    
                    st.markdown("#### Standard Metrics (Not Applicable for Banks)")
                    st.caption("Debt-to-Equity, Current Ratio, Interest Coverage are not meaningful for banks. See banking-specific metrics above.")
                else:
                    metric_rows = []
                    for mname, mresult in metrics.items():
                        if mresult.value is not None:
                            metric_rows.append({
                                "Metric": mresult.name,
                                "Value": format_metric_value(mresult.value, mresult.unit),
                                "Period": mresult.period,
                                "Formula": mresult.formula,
                            })
                    if metric_rows:
                        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
                    else:
                        st.info("No computed metrics available.")
            
            # Source attribution
            st.markdown("---")
            st.markdown("### Data Sources & Provenance")
            latest_year = df.index[-1]
            latest_row = df.loc[latest_year]
            st.markdown(f"""
            - **Latest Period**: FY{int(latest_year)} ({period_type})
            - **Consolidation**: {'Consolidated' if consolidated else 'Standalone'}
            - **Filed Date**: {latest_row.get('filed_at', 'N/A')}
            - **Source**: {latest_row.get('source_url', 'Company filing')}
            - **Quality**: {latest_row.get('quality_flag', 'unknown')}
            """)
            
    except Exception as e:
        st.error(f"Error loading fundamentals: {e}")

# ------------------------------------------------------------------- Tab 6: Q&A Assistant
with tab_qa:
    render_disclaimer()
    st.subheader("Research Assistant — Ask Questions About Companies, Models & Performance")
    st.caption("This assistant provides grounded, cited answers from verified data. It does not give investment advice.")
    
    # Live indicator
    enable_web = st.session_state.get("enable_web_search", False)
    if enable_web:
        st.markdown("🟢 **Live web search enabled** — answers may include recent news, filings, and price data")
    else:
        st.markdown("⚪ **Live web search disabled** — answers based on local data only")
    
    # Example questions
    with st.expander("💡 Example Questions"):
        for ex in get_supported_question_examples():
            st.markdown(f"- {ex}")
    
    # Chat interface
    if "qa_messages" not in st.session_state:
        st.session_state.qa_messages = []
    
    # Display chat history
    for i, msg in enumerate(st.session_state.qa_messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("facts"):
                with st.expander("📊 Supporting Facts"):
                    for fact in msg["facts"]:
                        tier_badge = {1: "🟢", 2: "🔵", 3: "🟡", 4: "⚪"}.get(fact.get("tier", 4), "⚪")
                        st.markdown(f"{tier_badge} **{fact['name']}**: {fact['value']} {fact['unit']} ({fact['period']})")
                        if fact.get("formula"):
                            st.caption(f"  Formula: {fact['formula']}")
            if msg.get("sources"):
                with st.expander("📄 Sources"):
                    for src in msg["sources"]:
                        tier = src.get("credibility_tier", 4)
                        tier_label = {1: "Official", 2: "Major News", 3: "RSS Feed", 4: "Search"}.get(tier, "Unknown")
                        tier_badge = {1: "🟢", 2: "🔵", 3: "🟡", 4: "⚪"}.get(tier, "⚪")
                        filed = f" ({src['filed_date'][:10]})" if src.get("filed_date") else ""
                        st.markdown(f"{tier_badge} [{src['name']}]({src['url']}) — {tier_label}{filed}")
            if msg.get("warnings"):
                for w in msg["warnings"]:
                    st.warning(w)
            
            # "Search the web" button for assistant messages
            if msg["role"] == "assistant" and enable_web:
                col1, col2 = st.columns([1, 6])
                with col1:
                    if st.button("🔍 Search Web", key=f"web_search_{i}", help="Search the web for more information on this question"):
                        # Get the user question that led to this answer
                        user_msg_idx = i - 1
                        if user_msg_idx >= 0 and st.session_state.qa_messages[user_msg_idx]["role"] == "user":
                            user_question = st.session_state.qa_messages[user_msg_idx]["content"]
                            
                            with st.spinner("Searching the web..."):
                                default_sym = stock if 'stock' in locals() else None
                                # Force web search by creating a routed question with needs_web=True
                                from src.assistant.router import route_question, IntentType
                                from src.assistant.answer import answer_general_web
                                from src.assistant.synthesis import answer_with_web
                                from src.assistant.contracts import AnswerContract
                                
                                routed = route_question(user_question, default_symbol=default_sym)
                                routed.needs_web = True
                                routed.web_query_hints = [user_question]
                                
                                local_answer = answer_general_web(routed)
                                result = answer_with_web(routed, local_answer)
                            
                            # Replace this assistant message with the web-enhanced one
                            st.session_state.qa_messages[i] = {
                                "role": "assistant",
                                "content": result.answer_text,
                                "facts": [f.to_dict() for f in result.facts],
                                "sources": [s.to_dict() for s in result.sources],
                                "warnings": result.warnings,
                            }
                            st.rerun()
    
    # Chat input
    user_question = st.chat_input("Ask about financials, predictions, performance, or definitions...")
    if user_question:
        # Add user message
        st.session_state.qa_messages.append({"role": "user", "content": user_question})
        
        # Get answer
        with st.spinner("Researching..."):
            # Use selected stock from sidebar as default
            default_sym = stock if 'stock' in locals() else None
            
            # Apply web search settings
            enable_web = st.session_state.get("enable_web_search", False)

            result = answer(user_question, default_symbol=default_sym, enable_web=enable_web)
        
        # Format answer for display
        answer_md = result.answer_text
        
        # Add assistant message with tier info
        st.session_state.qa_messages.append({
            "role": "assistant",
            "content": answer_md,
            "facts": [f.to_dict() for f in result.facts],
            "sources": [s.to_dict() for s in result.sources],
            "warnings": result.warnings,
        })
        
        # Rerun to show new message
        st.rerun()
