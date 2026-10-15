"""Risk, position-sizing, and portfolio backtesting utilities."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def compute_position_size(
    reliability_score: float,
    uncertainty: float,
    vol_20: float,
    predicted_prob: float,
    max_position: float = 0.20,
    target_vol: float = 0.15,
    kelly_fraction: float = 0.25,
    uncertainty_cap: float = 0.20,
) -> float:
    """Return long-only exposure in [0, max_position].

    Exposure is capped by reliability, disagreement-adjusted volatility
    targeting, and a conservative Kelly upper bound. A calibrated probability
    at or below 0.5 yields no long exposure; this is sizing research, not advice.
    """
    values = [reliability_score, uncertainty, vol_20, predicted_prob, max_position, target_vol, kelly_fraction, uncertainty_cap]
    if not all(np.isfinite(v) for v in values):
        return 0.0
    if max_position < 0 or target_vol < 0 or kelly_fraction < 0 or uncertainty_cap <= 0:
        raise ValueError("sizing limits must be non-negative and uncertainty_cap positive")
    if predicted_prob <= 0.5 or max_position == 0:
        return 0.0

    reliability = float(np.clip(reliability_score, 0.0, 1.0))
    disagreement = max(0.0, uncertainty)
    daily_vol = max(0.0, vol_20)
    probability = float(np.clip(predicted_prob, 0.0, 1.0))

    base = reliability * max_position
    penalty = min(1.0, disagreement / uncertainty_cap)
    base *= 1.0 - 0.5 * penalty
    annual_vol = daily_vol * np.sqrt(252.0)
    if annual_vol > 0.0:
        base *= min(1.5, target_vol / annual_vol)
    edge = probability - 0.5
    kelly_cap = max(0.0, 2.0 * edge) * kelly_fraction * max_position
    return float(np.clip(min(base, kelly_cap, max_position), 0.0, max_position))


def portfolio_optimizer(
    positions: Dict[str, float],
    max_gross: float = 1.0,
    max_single: float = 0.20,
) -> Dict[str, float]:
    """Clip individual exposures and scale proportionally to gross exposure."""
    if not np.isfinite(max_gross) or not np.isfinite(max_single) or max_gross < 0 or max_single < 0:
        raise ValueError("exposure limits must be finite and non-negative")
    clean = {}
    for ticker, value in positions.items():
        v = float(value)
        clean[ticker] = float(np.clip(v, 0.0, max_single)) if np.isfinite(v) else 0.0
    total = sum(clean.values())
    if total > max_gross and total > 0:
        factor = max_gross / total
        clean = {ticker: value * factor for ticker, value in clean.items()}
    return clean


def compute_risk_metrics(
    returns: pd.Series,
    benchmark: Optional[pd.Series] = None,
    risk_free: float = 0.0,
) -> Dict[str, Optional[float]]:
    """Compute common daily-return risk metrics using explicit annualization."""
    r = pd.Series(returns, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) == 0:
        return {}
    if not np.isfinite(risk_free):
        raise ValueError("risk_free must be finite")
    if (r <= -1.0).any():
        raise ValueError("daily returns cannot be less than or equal to -100%")

    ann_factor = np.sqrt(252.0)
    excess = r - risk_free / 252.0
    wealth = (1.0 + r).cumprod()
    wealth_with_start = pd.concat([pd.Series([1.0], index=[-1]), wealth.reset_index(drop=True)])
    drawdown = wealth_with_start / wealth_with_start.cummax() - 1.0
    annual_return = float(wealth.iloc[-1] ** (252.0 / len(r)) - 1.0)
    sample_vol = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    gains = float(r[r > 0].sum())
    losses = float(abs(r[r < 0].sum()))

    metrics: Dict[str, Optional[float]] = {
        "total_return": float(wealth.iloc[-1] - 1.0),
        "annual_return": annual_return,
        "annual_vol": sample_vol * ann_factor,
        "sharpe": float(excess.mean() / sample_vol * ann_factor) if sample_vol > 0 else 0.0,
        "sortino": float(excess.mean() / downside_dev * ann_factor) if downside_dev > 0 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "calmar": float(annual_return / abs(drawdown.min())) if drawdown.min() < 0 else 0.0,
        "win_rate": float((r > 0).mean()),
        "profit_factor": gains / losses if losses > 0 else None,
        "avg_win": float(r[r > 0].mean()) if (r > 0).any() else 0.0,
        "avg_loss": float(r[r < 0].mean()) if (r < 0).any() else 0.0,
    }
    if benchmark is not None:
        b = pd.Series(benchmark, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
        common = r.index.intersection(b.index)
        if len(common) > 1:
            rc, bc = r.loc[common], b.loc[common]
            bvar = float(bc.var(ddof=1))
            beta = float(rc.cov(bc) / bvar) if bvar > 0 else 0.0
            tracking = float((rc - bc).std(ddof=1))
            metrics.update({
                "beta": beta,
                "alpha": float((rc.mean() - beta * bc.mean()) * 252.0),
                "correlation": float(rc.corr(bc)) if rc.std(ddof=1) > 0 and bc.std(ddof=1) > 0 else 0.0,
                "information_ratio": float((rc - bc).mean() * ann_factor / (tracking * ann_factor)) if tracking > 0 else 0.0,
            })
    return metrics


def compute_turnover(positions: pd.Series) -> pd.Series:
    """One-way turnover from consecutive target exposures."""
    p = pd.Series(positions, dtype=float)
    if p.empty:
        return pd.Series(dtype=float, index=p.index)
    return p.diff().abs().fillna(abs(float(p.iloc[0])))


def run_backtest_detailed(
    test_res: pd.DataFrame,
    features: pd.DataFrame,
    cost_per_trade: float = 0.001,
    max_position: float = 0.20,
    target_vol: float = 0.15,
    use_position_size: bool = True,
    max_gross_exposure: float = 1.0,
) -> Dict[str, object]:
    """Backtest available forward close-to-close returns with explicit costs.

    The bundled features contain close-to-close ``ret_1`` only. Therefore this
    function uses the next session's close-to-close return and is not an
    open-to-close executable simulation; this limitation is surfaced in the
    result metadata and should be addressed when point-in-time open prices are
    wired into the pipeline.
    """
    if cost_per_trade < 0 or max_position < 0 or target_vol < 0 or max_gross_exposure < 0:
        raise ValueError("cost and exposure parameters must be non-negative")
    required_test = {"date", "stock"}
    required_features = {"ticker", "ret_1"}
    if not required_test.issubset(test_res.columns) or not required_features.issubset(features.columns):
        raise ValueError("test_res requires date/stock and features requires ticker/ret_1")

    f = features.copy()
    if "date" not in f.columns:
        f["date"] = pd.to_datetime(f.index)
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values(["ticker", "date"])
    f["next_ret"] = f.groupby("ticker", sort=False)["ret_1"].shift(-1)
    merged = test_res.copy()
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.merge(f[["date", "ticker", "next_ret"]], left_on=["date", "stock"], right_on=["date", "ticker"], how="inner")
    merged = merged.dropna(subset=["next_ret"]).sort_values(["date", "stock"]).reset_index(drop=True)
    if merged.empty:
        raise ValueError("no test predictions align to a realized next-session return")

    if use_position_size and "position_size" in merged:
        merged["position"] = merged["position_size"].clip(lower=0.0, upper=max_position)
    elif {"TRADE", "pred_label"}.issubset(merged.columns):
        merged["position"] = np.where((merged["TRADE"] == 1) & (merged["pred_label"] == 1), max_position, 0.0)
    else:
        raise ValueError("need position_size or legacy TRADE and pred_label columns")
    # Respect the aggregate gross exposure cap on each date.
    gross = merged.groupby("date")["position"].transform("sum")
    scale = np.where(gross > max_gross_exposure, max_gross_exposure / gross, 1.0)
    merged["position"] = merged["position"] * scale

    merged["gross_ret"] = merged["position"] * merged["next_ret"]
    merged["turnover"] = merged.groupby("stock", sort=False)["position"].transform(compute_turnover)
    merged["cost"] = merged["turnover"] * cost_per_trade
    merged["net_ret"] = merged["gross_ret"] - merged["cost"]

    daily = merged.groupby("date", sort=True).agg(
        strategy_ret=("net_ret", "sum"), gross_ret=("gross_ret", "sum"), cost=("cost", "sum"),
        turnover=("turnover", "sum"), position=("position", "sum"),
    ).reset_index()
    returns_wide = merged.pivot(index="date", columns="stock", values="next_ret").sort_index().fillna(0.0)
    daily = daily.set_index("date").reindex(returns_wide.index).reset_index()
    daily["ew_ret"] = returns_wide.mean(axis=1).to_numpy()
    bnh_equity = (1.0 + returns_wide).cumprod().mean(axis=1)
    daily["bnh_ret"] = bnh_equity.pct_change().fillna(bnh_equity.iloc[0] - 1.0).to_numpy()
    daily = daily.sort_values("date").reset_index(drop=True)

    equity = {
        "strategy": (1.0 + daily["strategy_ret"]).cumprod(),
        "bnh": (1.0 + daily["bnh_ret"]).cumprod(),
        "ew": (1.0 + daily["ew_ret"]).cumprod(),
    }
    strat = pd.Series(daily["strategy_ret"].to_numpy(), index=daily["date"])
    bnh = pd.Series(daily["bnh_ret"].to_numpy(), index=daily["date"])
    ew = pd.Series(daily["ew_ret"].to_numpy(), index=daily["date"])
    per_stock: dict[str, object] = {}
    for stock in merged["stock"].unique():
        sdf = merged[merged["stock"] == stock].sort_values("date")
        per_stock[str(stock)] = {
            "metrics": compute_risk_metrics(pd.Series(sdf["net_ret"].to_numpy(), index=sdf["date"]),
                                            pd.Series(sdf["next_ret"].to_numpy(), index=sdf["date"])),
            "total_trades": int((sdf["position"].diff().abs().fillna(sdf["position"]).gt(0)).sum()),
            "avg_position": float(sdf["position"].mean()),
            "max_position": float(sdf["position"].max()),
        }
    return {
        "daily_returns": daily,
        "merged": merged,
        "risk_metrics": {"strategy": compute_risk_metrics(strat, bnh), "bnh": compute_risk_metrics(bnh), "ew": compute_risk_metrics(ew)},
        "per_stock": per_stock,
        "equity_curves": equity,
        "turnover_series": daily.set_index("date")["turnover"],
        "metadata": {"return_alignment": "next-session close-to-close", "execution_open_prices_available": False,
                     "cost_per_trade": float(cost_per_trade), "max_gross_exposure": float(max_gross_exposure)},
    }
