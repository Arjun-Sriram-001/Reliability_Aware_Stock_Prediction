"""Selective-prediction evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def risk_coverage_curve(y_true, y_pred, reliability_score) -> pd.DataFrame:
    """Return the empirical error risk as the highest-score cases are retained."""
    y = np.asarray(y_true)
    pred = np.asarray(y_pred)
    score = np.asarray(reliability_score, dtype=float)
    if y.ndim != 1 or pred.shape != y.shape or score.shape != y.shape:
        raise ValueError("y_true, y_pred, and reliability_score must be aligned 1D arrays")
    if len(y) == 0 or not np.isfinite(score).all():
        raise ValueError("inputs must be non-empty and scores finite")
    order = np.argsort(-score, kind="stable")
    errors = (pred[order] != y[order]).astype(float)
    kept = np.arange(1, len(y) + 1)
    return pd.DataFrame({
        "coverage": kept / len(y),
        "risk": np.cumsum(errors) / kept,
        "n_selected": kept,
    })


def aurc(curve: pd.DataFrame) -> float:
    """Area under the risk–coverage curve using left-step integration."""
    if curve.empty:
        raise ValueError("curve must not be empty")
    coverage = curve["coverage"].to_numpy(dtype=float)
    risk = curve["risk"].to_numpy(dtype=float)
    if np.any(np.diff(coverage) < 0) or coverage[-1] > 1.0:
        raise ValueError("coverage must be increasing and at most one")
    widths = np.diff(np.r_[0.0, coverage])
    return float(np.sum(widths * risk))


def evaluate_selective(y_true, y_pred, reliability_score) -> dict[str, object]:
    curve = risk_coverage_curve(y_true, y_pred, reliability_score)
    return {"aurc": aurc(curve), "risk_coverage": curve}
