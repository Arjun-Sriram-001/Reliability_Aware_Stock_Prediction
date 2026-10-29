import numpy as np
import pandas as pd

from src.features import add_features, add_target
from src.targets import build_targets


def _prices(n=100):
    rng = np.random.default_rng(7)
    returns = rng.normal(0.0004, 0.01, size=n)
    close = 100 * np.cumprod(1 + returns)
    return pd.DataFrame({
        "Open": close * (1 - 0.002), "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1000, 5000, size=n),
    }, index=pd.date_range("2020-01-01", periods=n, freq="B"))


def test_features_at_t_do_not_change_when_future_rows_are_removed():
    prices = _prices()
    cutoff = prices.index[74]
    full_features = add_features(prices)
    truncated_features = add_features(prices.loc[:cutoff])
    pd.testing.assert_frame_equal(
        full_features.loc[:cutoff], truncated_features,
        check_exact=False, rtol=1e-12, atol=1e-12,
    )


def test_direction_target_at_t_uses_only_the_next_close():
    prices = _prices(12)
    features = add_target(prices, add_features(prices))
    t = prices.index[5]
    expected = float(prices.loc[prices.index[6], "Close"] > prices.loc[t, "Close"])
    assert features.loc[t, "target"] == expected
    assert np.isnan(features.iloc[-1]["target"])


def test_horizon_targets_are_forward_aligned():
    dates = pd.date_range("2024-01-01", periods=10)
    panel = pd.DataFrame({"date": dates, "ticker": "A", "Close": np.arange(10.0) + 100})
    target = build_targets(panel, horizon=5)
    assert target.loc[0, "T2_direction_5d"] == 1.0
    assert target.loc[0, "forward_return_5d"] == (105 / 100) - 1
    assert target["T2_direction_5d"].iloc[-5:].isna().all()
    assert target["T3_realized_vol_5d"].iloc[-5:].isna().all()
