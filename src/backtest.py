"""Backtest module - uses risk.py for detailed analysis."""
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.risk import run_backtest_detailed


def run_backtest(
    cost_per_trade: float = 0.001,
    max_position: float = 0.20,
    target_vol: float = 0.15,
    use_position_size: bool = True,
) -> Dict:
    """Run backtest and print summary (legacy compatible)."""
    test_res = pd.read_csv("data/predictions/final_test_with_reliability.csv", parse_dates=["date"])
    
    features = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    features["date"] = pd.to_datetime(features.index)
    
    result = run_backtest_detailed(
        test_res=test_res,
        features=features,
        cost_per_trade=cost_per_trade,
        max_position=max_position,
        target_vol=target_vol,
        use_position_size=use_position_size,
    )
    
    merged = result["merged"]
    daily = result["daily_returns"]
    
    for stock in merged["stock"].unique():
        sdf = merged[merged["stock"] == stock].sort_values("date")
        bnh_cum = (1 + sdf["next_ret"]).cumprod().iloc[-1]
        trade_cum = (1 + sdf["net_ret"]).cumprod().iloc[-1]
        print(f"{stock}: B&H = {bnh_cum:.2f}x | Model = {trade_cum:.2f}x")
        
    bnh_total = (1 + daily["bnh_ret"]).cumprod().iloc[-1]
    trade_total = (1 + daily["strategy_ret"]).cumprod().iloc[-1]
    print(f"\nOverall Portfolio: B&H = {bnh_total:.2f}x | Model = {trade_total:.2f}x")
    
    return result


if __name__ == "__main__":
    run_backtest()