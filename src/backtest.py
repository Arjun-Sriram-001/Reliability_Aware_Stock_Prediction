import pandas as pd
import numpy as np

def run_backtest():
    test_res = pd.read_csv("data/predictions/final_test_with_reliability.csv", parse_dates=["date"])
    
    # Load features for returns
    features = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    features["date"] = pd.to_datetime(features.index)
    
    # Next day return is the ret_1 of the next row (since ret_1 at t+1 = (Close(t+1)-Close(t))/Close(t))
    # Let's shift ret_1 by -1 to align with today's decision
    features["next_ret"] = features.groupby("ticker")["ret_1"].shift(-1).fillna(0)
    
    merged = test_res.merge(features[["date", "ticker", "next_ret"]], left_on=["date", "stock"], right_on=["date", "ticker"], how="inner")
    
    cost_per_trade = 0.001 # 0.1%
    
    # Buy and hold strategy: return is simply next_ret for all valid days
    merged["bnh_ret"] = merged["next_ret"]
    
    # Trading strategy: if TRADE==1 and pred_label==1, we buy today's close, sell tomorrow's close
    # We pay cost to buy and cost to sell = 2 * cost_per_trade
    # If we predict 0, we do nothing (0 return)
    # If TRADE == 0, we do nothing
    
    # Optimization: if we held yesterday, we don't pay buy cost again, but let's stick to a simpler independent trade logic
    # independent daily trades:
    merged["trade_ret"] = np.where(
        (merged["TRADE"] == 1) & (merged["pred_label"] == 1),
        merged["next_ret"] - (2 * cost_per_trade),
        0
    )
    
    # Cumulative returns per stock
    for stock in merged["stock"].unique():
        sdf = merged[merged["stock"] == stock].sort_values("date")
        bnh_cum = (1 + sdf["bnh_ret"]).cumprod().iloc[-1]
        trade_cum = (1 + sdf["trade_ret"]).cumprod().iloc[-1]
        print(f"{stock}: B&H = {bnh_cum:.2f}x | Model = {trade_cum:.2f}x")
        
    # Overall average return
    bnh_total = (1 + merged.groupby("date")["bnh_ret"].mean()).cumprod().iloc[-1]
    trade_total = (1 + merged.groupby("date")["trade_ret"].mean()).cumprod().iloc[-1]
    print(f"\nOverall Portfolio: B&H = {bnh_total:.2f}x | Model = {trade_total:.2f}x")

if __name__ == "__main__":
    run_backtest()
