"""Forecast targets for the research pipeline; all targets are point-in-time."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_targets(panel: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Return T1–T4 targets indexed row-for-row with ``panel``.

    Required columns: ``date``, ``ticker``, ``Close``. T1 is next-session
    direction; T2 is forward ``horizon``-session direction; T3 is the standard
    deviation of the next ``horizon`` close-to-close returns; T4 marks the
    cross-sectional top and bottom terciles of forward returns (middle rows
    are NaN). The output never backfills labels at the end of a series.
    """
    required = {"date", "ticker", "Close"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if horizon != 5:
        raise ValueError("the specified T2/T3 targets use a five-session horizon")

    out = panel.copy()
    out["date"] = pd.to_datetime(out["date"])
    if out.duplicated(["date", "ticker"]).any():
        raise ValueError("panel must have at most one row per date and ticker")
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)

    groups = out.groupby("ticker", sort=False)
    close = out["Close"].astype(float)
    next_close = groups["Close"].shift(-1).astype(float)
    forward_close = groups["Close"].shift(-horizon).astype(float)
    out["T1_direction"] = (next_close > close).where(next_close.notna()).astype(float)
    out["T2_direction_5d"] = (forward_close > close).where(forward_close.notna()).astype(float)

    daily_return = groups["Close"].pct_change(fill_method=None)
    future_returns = daily_return.groupby(out["ticker"], sort=False).shift(-1)
    out["T3_realized_vol_5d"] = (
        future_returns.groupby(out["ticker"], sort=False)
        .transform(lambda s: s.iloc[::-1].rolling(horizon, min_periods=horizon).std().iloc[::-1])
    )

    forward_return = forward_close / close - 1.0
    out["forward_return_5d"] = forward_return.where(forward_close.notna())
    out["T4_top_bottom_tercile"] = np.nan
    for _, indices in out.groupby("date", sort=False).groups.items():
        idx = list(indices)
        valid = out.loc[idx, "forward_return_5d"].dropna()
        if len(valid) < 3:
            continue
        ranks = valid.rank(method="first", pct=True)
        out.loc[ranks.index[ranks <= (1.0 / 3.0)], "T4_top_bottom_tercile"] = 0.0
        out.loc[ranks.index[ranks > (2.0 / 3.0)], "T4_top_bottom_tercile"] = 1.0
    return out
