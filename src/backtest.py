"""Backtest command-line entry point using the shared risk implementation."""
from __future__ import annotations

import pandas as pd

from src.risk import compute_position_size, run_backtest_detailed
from src.settings import load_config


def run_backtest(
    cost_per_trade: float | None = None,
    max_position: float | None = None,
    target_vol: float | None = None,
    use_position_size: bool = True,
):
    """Run the bundled frozen test predictions and print a concise summary."""
    backtest_config = load_config("backtest")
    reliability_config = load_config("reliability")
    cost_per_trade = backtest_config["cost_per_trade"] if cost_per_trade is None else cost_per_trade
    max_position = backtest_config["max_position"] if max_position is None else max_position
    target_vol = backtest_config["target_annual_volatility"] if target_vol is None else target_vol
    test_res = pd.read_csv("data/predictions/final_test_with_reliability.csv", parse_dates=["date"])
    if "split" in test_res.columns:
        test_res = test_res.loc[test_res["split"].eq("test")].copy()
    test_res["position_size"] = test_res.apply(
        lambda row: compute_position_size(
            row["reliability_score"], row["uncertainty"], row["vol_20"], row["calibrated_p_up"],
            max_position=max_position, target_vol=target_vol,
            kelly_fraction=backtest_config["kelly_fraction"],
            uncertainty_cap=reliability_config["uncertainty_cap"],
        ),
        axis=1,
    )
    features = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    features["date"] = pd.to_datetime(features.index)
    result = run_backtest_detailed(
        test_res=test_res,
        features=features,
        cost_per_trade=cost_per_trade,
        max_position=max_position,
        target_vol=target_vol,
        max_gross_exposure=backtest_config["max_gross_exposure"],
        use_position_size=use_position_size,
    )
    for stock, data in result["per_stock"].items():
        metrics = data["metrics"]
        print(f"{stock}: model total return = {metrics.get('total_return', 0.0):.2%}")
    metrics = result["risk_metrics"]
    print("\nPortfolio metrics")
    for strategy in ("strategy", "bnh", "ew"):
        m = metrics[strategy]
        print(f"{strategy}: total return {m['total_return']:.2%}, Sharpe {m['sharpe']:.3f}, max drawdown {m['max_drawdown']:.2%}")
    print(f"Return alignment: {result['metadata']['return_alignment']} (not an open-to-close simulation)")
    return result


if __name__ == "__main__":
    run_backtest()
