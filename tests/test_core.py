import json

import numpy as np
import pandas as pd
import pytest

from src.conformal import AdaptiveConformalController, SplitConformalClassifier, SplitConformalRegressor
from src.prediction_log import append_predictions, load_records
from src.risk import compute_position_size, compute_risk_metrics, portfolio_optimizer, run_backtest_detailed
from src.selective import aurc, risk_coverage_curve
from src.splits import PurgedWalkForwardSplit
from src.targets import build_targets
from src.validation_metrics import block_bootstrap_ci, classification_metrics, diebold_mariano


def test_purged_walk_forward_splits_are_ordered_and_disjoint():
    X = np.zeros((100, 1))
    cv = PurgedWalkForwardSplit(n_splits=4, test_size=10, min_train_size=20, horizon=3, embargo=2)
    folds = list(cv.split(X))
    assert len(folds) == 4
    for train, test in folds:
        assert train.max() < test.min()
        assert test.max() - test.min() + 1 == 10
        assert test.min() - train.max() - 1 >= 5


def test_purged_split_rejects_unsorted_times():
    cv = PurgedWalkForwardSplit(n_splits=2, test_size=10, min_train_size=10)
    with pytest.raises(ValueError, match="sorted"):
        list(cv.split(np.zeros((30, 1)), times=[0, 2, 1] + list(range(3, 30))))


def test_targets_use_only_forward_labels_and_leave_tail_unknown():
    dates = pd.date_range("2024-01-01", periods=12)
    rows = []
    for ticker, base in [("A", 10.0), ("B", 20.0), ("C", 30.0)]:
        for i, date in enumerate(dates):
            rows.append({"date": date, "ticker": ticker, "Close": base + i})
    result = build_targets(pd.DataFrame(rows), horizon=5)
    a = result[result.ticker == "A"].reset_index(drop=True)
    assert a.loc[0, "T1_direction"] == 1
    assert a.loc[0, "T2_direction_5d"] == 1
    assert a.loc[0, "forward_return_5d"] == pytest.approx(0.5)
    assert pd.isna(a.loc[len(a) - 1, "T1_direction"])
    assert pd.isna(a.loc[len(a) - 5, "T2_direction_5d"])


def test_conformal_classifier_and_regressor():
    classifier = SplitConformalClassifier(alpha=0.2).fit([0.1, 0.8, 0.7, 0.2, 0.9], [0, 1, 1, 0, 1])
    sets = classifier.predict_sets([0.8, 0.5])
    assert 1 in sets[0]
    assert set(sets[1]).issubset({0, 1})
    regressor = SplitConformalRegressor(alpha=0.2).fit([1, 2, 3, 4, 5], [1, 1, 3, 5, 5])
    intervals = regressor.predict_interval([0, 2])
    assert intervals.shape == (2, 2)
    assert np.all(intervals[:, 0] <= intervals[:, 1])


def test_adaptive_conformal_controller_reacts_to_miss():
    controller = AdaptiveConformalController(alpha=0.1, gamma=0.02)
    assert controller.update(True) < 0.1
    assert controller.update(False) > controller.target_alpha - 0.001


def test_selective_curve_and_aurc():
    curve = risk_coverage_curve([1, 0, 1], [1, 1, 0], [0.9, 0.8, 0.1])
    assert list(curve.coverage) == pytest.approx([1/3, 2/3, 1.0])
    assert curve.iloc[0].risk == 0
    assert 0 <= aurc(curve) <= 1


def test_classification_metrics_and_statistical_helpers_are_deterministic():
    metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert metrics["accuracy"] == 1
    assert metrics["auc"] == 1
    assert 0 <= metrics["ece"] <= 1
    assert block_bootstrap_ci([1, 2, 3, 4], block_length=2, n_resamples=100, seed=3) == block_bootstrap_ci([1, 2, 3, 4], block_length=2, n_resamples=100, seed=3)
    result = diebold_mariano([1, 1, 1, 1], [0, 0, 0, 0])
    assert result["mean_loss_difference"] == 1
    assert 0 <= result["p_value"] <= 1


def test_position_sizing_and_optimizer_respect_caps():
    size = compute_position_size(0.8, 0.05, 0.01, 0.9)
    assert 0 <= size <= 0.20
    assert compute_position_size(0.8, 0.05, 0.01, 0.4) == 0
    optimized = portfolio_optimizer({"A": 0.4, "B": 0.2, "C": -0.1}, max_gross=0.3, max_single=0.2)
    assert sum(optimized.values()) == pytest.approx(0.3)
    assert max(optimized.values()) <= 0.2
    assert all(v >= 0 for v in optimized.values())


def test_risk_metrics_known_values_and_empty_series():
    metrics = compute_risk_metrics(pd.Series([0.1, -0.1, 0.0]))
    assert metrics["total_return"] == pytest.approx(-0.01)
    assert metrics["win_rate"] == pytest.approx(1 / 3)
    assert metrics["max_drawdown"] < 0
    assert compute_risk_metrics(pd.Series(dtype=float)) == {}


def test_backtest_synthetic_known_returns_and_gross_cap():
    dates = pd.date_range("2024-01-01", periods=4)
    features = pd.DataFrame({"ticker": ["A"] * 4 + ["B"] * 4,
                             "ret_1": [0.0, 0.1, -0.1, 0.0] * 2},
                            index=list(dates) * 2)
    test = pd.DataFrame({"date": [dates[0], dates[0]], "stock": ["A", "B"],
                         "position_size": [0.4, 0.4], "pred_label": [1, 1]})
    result = run_backtest_detailed(test, features, cost_per_trade=0, max_position=0.5,
                                   max_gross_exposure=0.5)
    assert result["merged"].groupby("date").position.sum().max() <= 0.5
    assert result["daily_returns"].iloc[0].strategy_ret == pytest.approx(0.05)
    assert result["metadata"]["execution_open_prices_available"] is False


def test_prediction_log_is_idempotent_and_detects_conflict(tmp_path):
    path = tmp_path / "predictions.jsonl"
    row = {"ticker": "A", "as_of_date": "2025-01-01", "target_date": "2025-01-02",
           "model_version": "v1", "p_up": 0.6}
    assert append_predictions(path, [row]) == 1
    assert append_predictions(path, [row]) == 0
    assert len(load_records(path)) == 1
    conflict = {**row, "p_up": 0.7}
    with pytest.raises(ValueError, match="conflicting"):
        append_predictions(path, [conflict])
    record = json.loads(path.read_text())
    record["p_up"] = 0.2
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_records(path)
