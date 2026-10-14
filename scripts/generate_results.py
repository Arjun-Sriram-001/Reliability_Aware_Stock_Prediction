"""Regenerate a single source of truth from the project's frozen artifacts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("LR", "SVM", "RF", "MLP", "lstm", "gru", "attn_gru")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _block_accuracy_ci(frame: pd.DataFrame, correct, seed: int = 42) -> list[float] | None:
    per_date = frame.assign(_correct=np.asarray(correct, dtype=float)).groupby("date", sort=True)["_correct"].mean().to_numpy()
    if len(per_date) < 2:
        return None
    from src.validation_metrics import block_bootstrap_ci
    block_length = min(20, max(1, len(per_date) // 10))
    return list(block_bootstrap_ci(per_date, block_length=block_length, n_resamples=2000, seed=seed))


def _random_subset_pvalue(correct: np.ndarray, selected: np.ndarray, draws: int = 5000, seed: int = 0) -> float | None:
    n, k = len(correct), int(selected.sum())
    if k == 0 or k == n:
        return None
    observed = float(correct[selected].mean())
    rng = np.random.default_rng(seed)
    random_acc = np.fromiter((correct[rng.choice(n, k, replace=False)].mean() for _ in range(draws)), dtype=float, count=draws)
    return float((1 + np.sum(random_acc >= observed)) / (draws + 1))


def generate(output: Path | None = None) -> dict[str, Any]:
    from src.risk import compute_position_size, run_backtest_detailed
    from src.settings import load_config
    from src.validation_metrics import classification_metrics

    backtest_config = load_config("backtest")
    reliability_config = load_config("reliability")

    pred_dir = ROOT / "data" / "predictions"
    models: dict[str, Any] = {}
    for name in MODELS:
        path = pred_dir / f"{name}.csv"
        if not path.exists():
            continue
        all_rows = pd.read_csv(path, parse_dates=["date"])
        test = all_rows.loc[all_rows["split"].eq("test")].sort_values(["date", "stock"]).reset_index(drop=True)
        if test.empty:
            continue
        truth = test["true_label"].astype(int).to_numpy()
        probabilities = test["p_up"].astype(float).to_numpy()
        correct = (test["pred_label"].astype(int) == truth)
        models[name] = {
            "rows": int(len(test)),
            "stocks": int(test["stock"].nunique()),
            "period": {"start": test["date"].min(), "end": test["date"].max()},
            "metrics": classification_metrics(truth, probabilities),
            "accuracy_95_ci_block_bootstrap_by_date": _block_accuracy_ci(test, correct),
            "always_up_accuracy": float(np.mean(truth == 1)),
        }

    reliability_path = pred_dir / "final_test_with_reliability.csv"
    rel = pd.read_csv(reliability_path, parse_dates=["date"])
    rel = rel.loc[rel["split"].eq("test")].sort_values(["date", "stock"]).reset_index(drop=True)
    rel["position_size"] = rel.apply(
        lambda row: compute_position_size(
            row["reliability_score"], row["uncertainty"], row["vol_20"], row["calibrated_p_up"],
            max_position=backtest_config["max_position"],
            target_vol=backtest_config["target_annual_volatility"],
            kelly_fraction=backtest_config["kelly_fraction"],
            uncertainty_cap=reliability_config["uncertainty_cap"],
        ),
        axis=1,
    )
    rel_correct = (rel["pred_label"].astype(int) == rel["true_label"].astype(int)).to_numpy()
    selected = rel["TRADE"].astype(bool).to_numpy()
    reliability = {
        "test_rows": int(len(rel)),
        "overall_accuracy": float(rel_correct.mean()),
        "overall_accuracy_95_ci_block_bootstrap_by_date": _block_accuracy_ci(rel, rel_correct),
        "selected_coverage": float(selected.mean()),
        "selected_accuracy": float(rel_correct[selected].mean()) if selected.any() else None,
        "selected_accuracy_95_ci_block_bootstrap_by_date": _block_accuracy_ci(rel.loc[selected].reset_index(drop=True), rel_correct[selected]) if selected.any() else None,
        "rowwise_random_subset_p_value": _random_subset_pvalue(rel_correct, selected),
        "interpretation": "Exploratory row-wise random-subset comparison; it does not adjust for serial/cross-sectional dependence and is not a confirmatory significance test.",
    }

    feature_path = ROOT / "data" / "processed" / "features.csv"
    features = pd.read_csv(feature_path, index_col=0, parse_dates=True)
    features["date"] = pd.to_datetime(features.index)
    backtest = run_backtest_detailed(
        rel,
        features,
        cost_per_trade=backtest_config["cost_per_trade"],
        max_position=backtest_config["max_position"],
        target_vol=backtest_config["target_annual_volatility"],
        max_gross_exposure=backtest_config["max_gross_exposure"],
    )
    output_obj = {
        "schema_version": 1,
        "project": "Reliability-Aware Stock Prediction",
        "data": {
            "tickers": sorted(rel["stock"].unique().tolist()),
            "test_start": rel["date"].min(),
            "test_end": rel["date"].max(),
            "test_prediction_rows": int(len(rel)),
            "source_files": [
                "data/predictions/*.csv",
                "data/predictions/final_test_with_reliability.csv",
                "data/processed/features.csv",
                "config/backtest.yaml",
                "config/reliability.yaml",
            ],
            "limitations": [
                "Five current NSE stocks only; survivorship bias is not removed.",
                "Frozen historical model predictions; no live forward-test record.",
                "Backtest return alignment uses next-session close-to-close returns, not executable next-open returns.",
            ],
        },
        "classification_t1": models,
        "targets_t2_t3_t4": {"status": "not_evaluated", "reason": "The archive contains frozen one-day classification predictions only; these targets require retraining and separate out-of-sample forecasts."},
        "reliability_filter": reliability,
        "backtest": {
            "parameters": {
                "cost_per_trade": backtest_config["cost_per_trade"],
                "max_position": backtest_config["max_position"],
                "target_vol": backtest_config["target_annual_volatility"],
                "kelly_fraction": backtest_config["kelly_fraction"],
                "max_gross_exposure": backtest_config["max_gross_exposure"],
                "cost_units": "fraction per one-way exposure change",
            },
            "metrics": backtest["risk_metrics"],
            "metadata": backtest["metadata"],
        },
    }
    output_obj = _json_safe(output_obj)
    target = output or ROOT / "reports" / "results.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output_obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return output_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = generate(args.output)
    print(json.dumps({"output": str(args.output or ROOT / "reports" / "results.json"),
                      "test_rows": data["data"]["test_prediction_rows"],
                      "models": sorted(data["classification_t1"])}, indent=2))


if __name__ == "__main__":
    main()
