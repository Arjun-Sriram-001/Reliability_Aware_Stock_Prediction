"""Risk and position sizing utilities."""
import numpy as np
import pandas as pd
from typing import Dict, Optional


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
    """
    Compute continuous position size [0, max_position] based on:
    - Reliability score (meta-model confidence)
    - Model uncertainty (disagreement penalty)
    - Volatility targeting (scale to target annual vol)
    - Kelly criterion (reference, not directly used)
    """
    if not np.isfinite(reliability_score) or not np.isfinite(uncertainty) or not np.isfinite(vol_20):
        return 0.0

    base = reliability_score * max_position

    unc_penalty = min(1.0, uncertainty / uncertainty_cap)
    base *= (1.0 - 0.5 * unc_penalty)

    ann_vol = vol_20 * np.sqrt(252)
    if ann_vol > 0:
        vol_scalar = min(1.5, target_vol / ann_vol)
        base *= vol_scalar

    edge = predicted_prob - 0.5
    kelly = max(0.0, 2.0 * edge) * kelly_fraction * max_position

    final_size = min(base, max_position)
    return float(np.clip(final_size, 0.0, max_position))


def portfolio_optimizer(
    positions: Dict[str, float],
    max_gross: float = 1.0,
    max_single: float = 0.20,
) -> Dict[str, float]:
    """Scale positions to respect portfolio risk limits."""
    positions = {k: min(v, max_single) for k, v in positions.items()}
    total = sum(positions.values())
    if total > max_gross:
        scale = max_gross / total
        positions = {k: v * scale for k, v in positions.items()}
    return positions


def compute_risk_metrics(
    returns: pd.Series,
    benchmark: Optional[pd.Series] = None,
    risk_free: float = 0.0,
) -> Dict[str, float]:
    """Compute comprehensive risk metrics."""
    returns = returns.dropna()
    if len(returns) == 0:
        return {}

    ann_factor = np.sqrt(252)
    excess = returns - risk_free / 252

    metrics = {}
    metrics["total_return"] = float((1 + returns).prod() - 1)
    metrics["annual_return"] = float((1 + returns).prod() ** (252 / len(returns)) - 1)
    metrics["annual_vol"] = float(returns.std() * ann_factor)
    metrics["sharpe"] = float(excess.mean() / returns.std() * ann_factor) if returns.std() > 0 else 0.0

    downside = returns[returns < 0]
    metrics["sortino"] = float(excess.mean() / downside.std() * ann_factor) if len(downside) > 1 and downside.std() > 0 else 0.0

    cum = (1 + returns).cumprod()
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    metrics["max_drawdown"] = float(dd.min())
    metrics["calmar"] = float(metrics["annual_return"] / abs(metrics["max_drawdown"])) if metrics["max_drawdown"] != 0 else 0.0

    metrics["win_rate"] = float((returns > 0).mean())
    pos = returns[returns > 0]
    neg = returns[returns < 0]
    metrics["profit_factor"] = float(pos.sum() / abs(neg.sum())) if len(neg) > 0 and neg.sum() != 0 else np.inf
    metrics["avg_win"] = float(pos.mean()) if len(pos) > 0 else 0.0
    metrics["avg_loss"] = float(neg.mean()) if len(neg) > 0 else 0.0

    if benchmark is not None:
        bench = benchmark.dropna()
        common = returns.index.intersection(bench.index)
        if len(common) > 10:
            r = returns.loc[common]
            b = bench.loc[common]
            metrics["beta"] = float(r.cov(b) / b.var()) if b.var() > 0 else 0.0
            metrics["alpha"] = float(r.mean() - metrics["beta"] * b.mean()) * 252
            metrics["correlation"] = float(r.corr(b))
            tracking_err = (r - b).std() * ann_factor
            metrics["information_ratio"] = float((r - b).mean() * ann_factor / tracking_err) if tracking_err > 0 else 0.0

    return metrics


def compute_turnover(positions: pd.Series) -> pd.Series:
    """Daily turnover = sum of absolute position changes."""
    return positions.diff().abs().fillna(positions.iloc[0])


def run_backtest_detailed(
    test_res: pd.DataFrame,
    features: pd.DataFrame,
    cost_per_trade: float = 0.001,
    max_position: float = 0.20,
    target_vol: float = 0.15,
    use_position_size: bool = True,
) -> Dict:
    """
    Run detailed backtest with continuous position sizing.

    Returns dict with daily returns, risk metrics, equity curves, turnover.
    """
    features = features.copy()
    features["date"] = pd.to_datetime(features.index)
    features["next_ret"] = features.groupby("ticker")["ret_1"].shift(-1).fillna(0)

    merged = test_res.merge(
        features[["date", "ticker", "next_ret"]],
        left_on=["date", "stock"],
        right_on=["date", "ticker"],
        how="inner",
    ).sort_values(["date", "stock"]).reset_index(drop=True)

    if use_position_size and "position_size" in merged.columns:
        merged["position"] = merged["position_size"].clip(0, max_position)
    else:
        merged["position"] = np.where(
            (merged["TRADE"] == 1) & (merged["pred_label"] == 1),
            max_position,
            0.0,
        )

    merged["gross_ret"] = merged["position"] * merged["next_ret"]
    merged["turnover"] = merged.groupby("stock")["position"].transform(
        lambda x: x.diff().abs().fillna(x.iloc[0])
    )
    merged["cost"] = merged["turnover"] * cost_per_trade
    merged["net_ret"] = merged["gross_ret"] - merged["cost"]

    daily = merged.groupby("date").agg(
        strategy_ret=("net_ret", "sum"),
        gross_ret=("gross_ret", "sum"),
        cost=("cost", "sum"),
        turnover=("turnover", "sum"),
        position=("position", "sum"),
    ).reset_index()

    daily["bnh_ret"] = merged.groupby("date")["next_ret"].mean().values
    daily["ew_ret"] = merged.groupby("date")["next_ret"].apply(lambda x: x.mean()).values

    daily = daily.sort_values("date").reset_index(drop=True)

    equity = {
        "strategy": (1 + daily["strategy_ret"]).cumprod(),
        "bnh": (1 + daily["bnh_ret"]).cumprod(),
        "ew": (1 + daily["ew_ret"]).cumprod(),
    }

    strategy_metrics = compute_risk_metrics(daily["strategy_ret"], daily["bnh_ret"])
    bnh_metrics = compute_risk_metrics(daily["bnh_ret"])
    ew_metrics = compute_risk_metrics(daily["ew_ret"])

    per_stock = {}
    for stock in merged["stock"].unique():
        sdf = merged[merged["stock"] == stock].sort_values("date")
        s_metrics = compute_risk_metrics(sdf["net_ret"], sdf["next_ret"])
        per_stock[stock] = {
            "metrics": s_metrics,
            "total_trades": int((sdf["position"].diff().abs() > 0).sum()),
            "avg_position": float(sdf["position"].mean()),
            "max_position": float(sdf["position"].max()),
        }

    return {
        "daily_returns": daily,
        "merged": merged,
        "risk_metrics": {
            "strategy": strategy_metrics,
            "bnh": bnh_metrics,
            "ew": ew_metrics,
        },
        "per_stock": per_stock,
        "equity_curves": equity,
        "turnover_series": daily.set_index("date")["turnover"],
    }