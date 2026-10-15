"""Small, dependency-light conformal prediction primitives."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable

import numpy as np


def _finite_sample_quantile(scores: Iterable[float], alpha: float) -> float:
    values = np.asarray(list(scores), dtype=float)
    values = values[np.isfinite(values)]
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    if values.size == 0:
        raise ValueError("at least one finite calibration score is required")
    rank = ceil((values.size + 1) * (1.0 - alpha))
    if rank > values.size:
        return float("inf")
    return float(np.partition(values, rank - 1)[rank - 1])


@dataclass(frozen=True)
class SplitConformalClassifier:
    alpha: float = 0.10
    quantile_: float | None = None

    def fit(self, probabilities, y_true) -> "SplitConformalClassifier":
        p = np.asarray(probabilities, dtype=float)
        y = np.asarray(y_true, dtype=int)
        if p.ndim == 1:
            p = np.column_stack([1.0 - p, p])
        if p.ndim != 2 or p.shape[1] != 2 or len(p) != len(y):
            raise ValueError("probabilities must be (n, 2) or positive-class (n,), aligned with y_true")
        if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
            raise ValueError("labels must be binary and probabilities finite")
        scores = 1.0 - p[np.arange(len(y)), y]
        return SplitConformalClassifier(self.alpha, _finite_sample_quantile(scores, self.alpha))

    def predict_sets(self, probabilities) -> list[tuple[int, ...]]:
        if self.quantile_ is None:
            raise RuntimeError("fit must be called before predict_sets")
        p = np.asarray(probabilities, dtype=float)
        if p.ndim == 1:
            p = np.column_stack([1.0 - p, p])
        if p.ndim != 2 or p.shape[1] != 2:
            raise ValueError("probabilities must be (n, 2) or positive-class (n,)")
        return [tuple(int(c) for c in range(2) if 1.0 - row[c] <= self.quantile_) for row in p]


@dataclass(frozen=True)
class SplitConformalRegressor:
    alpha: float = 0.10
    center_: float | None = None
    radius_: float | None = None

    def fit(self, y_true, y_pred) -> "SplitConformalRegressor":
        y = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        if y.shape != pred.shape or y.ndim != 1:
            raise ValueError("y_true and y_pred must be aligned one-dimensional arrays")
        if not np.isfinite(y).all() or not np.isfinite(pred).all():
            raise ValueError("calibration values must be finite")
        residuals = np.abs(y - pred)
        return SplitConformalRegressor(self.alpha, 0.0, _finite_sample_quantile(residuals, self.alpha))

    def predict_interval(self, y_pred) -> np.ndarray:
        if self.radius_ is None:
            raise RuntimeError("fit must be called before predict_interval")
        pred = np.asarray(y_pred, dtype=float)
        return np.column_stack([pred - self.radius_, pred + self.radius_])


class AdaptiveConformalController:
    """Adaptive Conformal Inference alpha controller for sequential outcomes.

    This controller adapts the target quantile level; it does not itself prove
    coverage under arbitrary dependence or distribution shifts.
    """

    def __init__(self, alpha: float = 0.10, gamma: float = 0.01) -> None:
        if not 0.0 < alpha < 1.0 or gamma <= 0.0:
            raise ValueError("alpha must be in (0, 1) and gamma must be positive")
        self.target_alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, error: bool | int) -> float:
        miss = float(bool(error))
        self.target_alpha = float(np.clip(self.target_alpha + self.gamma * (self.target_alpha - miss), 1e-3, 0.999))
        return self.target_alpha
