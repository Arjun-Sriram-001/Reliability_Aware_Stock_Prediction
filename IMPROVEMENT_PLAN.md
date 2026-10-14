# Production-Ready Improvement Plan

## Core Philosophy Shift

| **Current** | **Proposed** |
|-------------|--------------|
| Binary "TRADE / DON'T TRADE" | **Continuous position sizing** (0-100% exposure) |
| Threshold-based (tau) | **Reliability score as position multiplier** |
| Single-stock view | **Portfolio dashboard** (all 5 stocks) |
| "Recommendation" language | **Risk signal / decision support** framing |
| Hidden poor performance | **Honest, prominent disclaimers** |

**Key Insight:** The `reliability_score` ∈ [0,1] already exists as a continuous measure. Use it directly for position sizing instead of discretizing at tau.

---

## 1. UI/UX Overhaul (`app/app.py`)

### New Tab Structure (4 Tabs)

```
┌─────────────────────────────────────────────────────────────┐
│  Dashboard | Single Stock | P&L Analysis | Model Diagnostics │
└─────────────────────────────────────────────────────────────┘
```

### Tab 1: Portfolio Dashboard (NEW)
- **All 5 stocks** in a grid: Current reliability_score, suggested exposure, predicted direction
- **Aggregate metrics:** Portfolio expected return, total exposure, diversification ratio
- **Heatmap:** Reliability scores across stocks × recent days
- **Risk budget view:** Capital allocation per stock based on reliability

### Tab 2: Single Stock Detail (Refactored from current Tab 1)
- Professional candlestick chart with:
  - Volume subplot
  - Prediction bands (confidence intervals on next-day return)
  - Regime indicators (volatility percentile, trend strength)
- **Position Sizing Card** (replaces binary banner):
  ```
  ┌─────────────────────────────────────┐
  │  Suggested Exposure: 34%            │
  │  Reliability Score: 0.512           │
  │  Uncertainty Penalty: -12%          │
  │  Vol Target Scaling: 0.8x           │
  │  ─────────────────────────────────  │
  │  Max Position: 20% | Kelly: 8%      │
  └─────────────────────────────────────┘
  ```
- Honest disclaimer banner (always visible):
  > ⚠️ **Research Only**: All models at chance (48.6%). Reliability filter p=0.85 vs random. Not financial advice.

### Tab 3: P&L Analysis (Integrates `src/backtest.py`)
- **Cumulative returns chart:** Model vs Buy & Hold vs Equal Weight
- **Risk Metrics Table:**
  | Metric | Model | B&H | Equal Weight |
  |--------|-------|-----|--------------|
  | Total Return | -4% | +12% | +8% |
  | Annualized Vol | 18% | 22% | 20% |
  | Sharpe Ratio | -0.22 | 0.55 | 0.40 |
  | Sortino Ratio | -0.31 | 0.82 | 0.58 |
  | Max Drawdown | -15% | -18% | -16% |
  | Calmar Ratio | -0.27 | 0.67 | 0.50 |
  | Win Rate | 49% | 52% | 51% |
  | Profit Factor | 0.92 | 1.35 | 1.18 |
  | Avg Turnover | 30%/day | 0% | 5%/day |
- **Per-stock breakdown** (expandable)
- **Walk-forward performance:** Rolling 60-day Sharpe over time
- **Cost analysis:** Gross vs net returns, turnover impact

### Tab 4: Model Diagnostics (NEW)
- **Calibration plot:** Predicted probability vs actual frequency (reliability diagram)
- **Uncertainty vs Accuracy scatter:** Does high model disagreement → lower accuracy?
- **Feature importance stability:** Attention weights over time (line chart)
- **Regime performance:** Accuracy in High/Low vol, Trending/Mean-reverting
- **Model disagreement heatmap:** 7 models × time, colored by agreement
- **Reliability score distribution:** Histogram with TRADE threshold marker

---

## 2. Decision Framework Refactor

### New Module: `src/risk.py`

```python
def compute_position_size(
    reliability_score: float,      # ∈ [0,1] from meta-model
    uncertainty: float,            # Model disagreement std
    vol_20: float,                 # 20-day realized vol
    predicted_prob: float,         # calibrated_p_up
    max_position: float = 0.20,    # 20% max per stock
    target_vol: float = 0.15,      # 15% annual target
    kelly_fraction: float = 0.25,  # 25% Kelly (conservative)
) -> float:
    """
    Returns position size as fraction of portfolio [0, max_position].
    
    Components:
    1. Base size from reliability_score
    2. Uncertainty penalty (reduce when models disagree)
    3. Volatility targeting (scale to target_vol)
    4. Kelly criterion (optional, using predicted_prob)
    5. Hard cap at max_position
    """
    # 1. Reliability-driven base
    base_size = reliability_score * max_position
    
    # 2. Uncertainty penalty (linear decay)
    uncertainty_penalty = min(1.0, uncertainty / 0.2)  # 0.2 = max observed
    base_size *= (1 - 0.5 * uncertainty_penalty)
    
    # 3. Volatility targeting
    ann_vol = vol_20 * np.sqrt(252)
    if ann_vol > 0:
        vol_scalar = min(1.5, target_vol / ann_vol)  # cap at 1.5x
        base_size *= vol_scalar
    
    # 4. Kelly (optional, for comparison)
    edge = predicted_prob - 0.5
    kelly_size = max(0, 2 * edge) * kelly_fraction * max_position
    
    # 5. Final: conservative blend, hard cap
    final_size = min(base_size, kelly_size, max_position)
    return max(0.0, final_size)


def portfolio_optimizer(
    position_sizes: Dict[str, float],
    max_gross_exposure: float = 1.0,
    max_single_stock: float = 0.20,
) -> Dict[str, float]:
    """Scale positions to respect portfolio risk limits."""
    total = sum(position_sizes.values())
    if total > max_gross_exposure:
        scale = max_gross_exposure / total
        return {k: v * scale for k, v in position_sizes.items()}
    return position_sizes
```

### Updated `src/reliability.py`
- Add `compute_position_size()` import
- Add `position_size` column to `final_test_with_reliability.csv`
- Keep `TRADE` column for backward compatibility (deprecated)

---

## 3. Backtest Enhancement (`src/backtest.py`)

### New Features
```python
def run_backtest_detailed(
    cost_per_trade: float = 0.001,
    max_position: float = 0.20,
    target_vol: float = 0.15,
    kelly_fraction: float = 0.25,
) -> Dict:
    """
    Returns dict with:
    - daily_returns (DataFrame: date, stock, strategy_ret, bnh_ret, position)
    - risk_metrics (dict: Sharpe, Sortino, MaxDD, Calmar, etc.)
    - turnover_series (daily gross turnover)
    - per_stock_metrics (dict of dicts)
    """
```

### Risk Metrics (use `empyrical` or manual calculation)
- **Sharpe Ratio** = mean(daily_ret) / std(daily_ret) * √252
- **Sortino Ratio** = mean(daily_ret) / std(negative daily_ret) * √252
- **Max Drawdown** = max peak-to-trough decline
- **Calmar Ratio** = Annual Return / Max Drawdown
- **Win Rate** = % days with positive return
- **Profit Factor** = Gross Profit / Gross Loss
- **Turnover** = Σ\|position_t - position_{t-1}\| / 2

---

## 4. Honest Communication Standards

### Mandatory Disclaimers (Every Tab)

```python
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
```

### Presentation Rules
- **Never** use "recommendation", "signal", "buy", "sell"
- **Use**: "model output", "risk estimate", "position sizing input", "exposure suggestion"
- Show **confidence intervals** on all metrics
- Display **actual test performance** next to every prediction
- Color-code: Blue (neutral info), not Green/Red (implying good/bad)

---

## 5. Technical Implementation Plan

### File Changes

| File | Change Type | Description |
|------|-------------|-------------|
| `app/app.py` | **Major rewrite** | 4-tab structure, portfolio view, position sizing card, honest disclaimers |
| `src/risk.py` | **New file** | Position sizing, Kelly, vol targeting, portfolio optimizer |
| `src/reliability.py` | **Modify** | Add `position_size` column to output CSV |
| `src/backtest.py` | **Enhance** | Risk metrics, detailed output, make importable |
| `requirements.txt` | **Add** | `empyrical` (or `quantstats`) for risk metrics |

### Implementation Order

| Priority | Task | Effort |
|----------|------|--------|
| **P0** | Restructure `app.py` to 4 tabs | High |
| **P0** | Add honest disclaimer banner (all tabs) | Low |
| **P0** | Replace binary banner with position sizing card | Medium |
| **P1** | Create `src/risk.py` with `compute_position_size()` | Medium |
| **P1** | Update `reliability.py` to output `position_size` | Low |
| **P1** | Build Portfolio Dashboard tab | High |
| **P2** | Enhance `backtest.py` with risk metrics | Medium |
| **P2** | Build P&L Analysis tab (integrate backtest) | High |
| **P3** | Build Model Diagnostics tab | Medium |
| **P3** | Add calibration plots, uncertainty analysis | Medium |

---

## 6. Configuration Decisions Needed

### Before Implementation, Decide:

1. **Position Sizing Method**
   - [ ] Simple: `reliability_score * max_position`
   - [ ] With uncertainty penalty (recommended)
   - [ ] With vol targeting (recommended)
   - [ ] Kelly criterion blend (recommended)

2. **Risk Limits**
   - Max position per stock: **20%** (default) | 10% | 30% | Configurable
   - Max gross exposure: **100%** (default) | 150% | Configurable
   - Target portfolio vol: **15% annual** (default) | 10% | 20%

3. **Transaction Costs**
   - Keep **0.1% per side** | Make configurable | Add slippage model

4. **Benchmark**
   - Buy & Hold (current) | Equal Weight Portfolio | Cash (0%) | All three

5. **Deployment Target**
   - Local only | Streamlit Cloud | Docker | All

---

## 7. Visual Design Guidelines

### Color Palette (Professional, Not Signaling)
| Use Case | Color | Hex |
|----------|-------|-----|
| Primary text | Dark slate | #1E293B |
| Secondary text | Medium slate | #64748B |
| Neutral info | Blue | #2563EB |
| Positive metric | Emerald | #059669 |
| Negative metric | Red | #DC2626 |
| Warning/Disclaimer | Amber | #D97706 |
| Background | Gray-50 | #F8FAFC |
| Card border | Gray-200 | #E2E8F0 |

### Typography
- Headers: System font stack, semibold
- Metrics: Tabular numerals, medium weight
- Disclaimers: Smaller, italic, amber background

### Chart Standards
- Plotly `template="plotly_white"`
- No green/red for up/down — use blue/orange or hollow/filled
- Always show uncertainty bands (shaded regions)
- Gridlines: Light gray, subtle

---

## 8. Testing & Validation

### Before Merge Checklist
- [ ] App runs without errors on all 4 tabs
- [ ] Position sizes ∈ [0, max_position] for all test rows
- [ ] Backtest metrics match manual calculation
- [ ] Disclaimers visible on every tab
- [ ] No "TRADE/DON'T TRADE" language remains (except deprecated column)
- [ ] Portfolio view shows all 5 stocks
- [ ] Risk metrics table populates correctly
- [ ] No hardcoded stock lists (use `final["stock"].unique()`)

### Performance Benchmarks
- App load time < 3 seconds
- Tab switch < 500ms
- Chart render < 1 second

---

## 9. Future Extensions (Out of Scope for This Plan)

- **Walk-forward retraining** (monthly model updates)
- **Alternative data** (news sentiment, macro factors)
- **Options-implied volatility** for calibration
- **Multi-horizon predictions** (1D, 5D, 20D)
- **Correlation-aware portfolio optimization**
- **Live data feed** (yfinance real-time)
- **User authentication / persistence**

---

## Summary

This plan transforms the project from a **binary classification demo** into a **risk-aware position sizing research platform** that:

1. **Uses existing assets** — No new models, data, or features
2. **Reframes output** — Continuous exposure vs binary decision
3. **Integrates backtest** — P&L analysis as core feature
4. **Communicates honestly** — Prominent limitations, no overclaiming
5. **Enables research** — Diagnostics to understand *why* it doesn't work

The result: A tool that honestly says *"Here's what the models think, here's how reliable they've been, here's what position size that implies, and by the way — it doesn't beat buy-and-hold."* That is a production-quality research tool.