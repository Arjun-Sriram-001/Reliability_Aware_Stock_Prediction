"""Evaluation metrics with explicit inputs and time-series-aware uncertainty."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def classification_metrics(y_true, probabilities, n_bins: int = 10) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError("y_true and probabilities must be non-empty aligned vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("labels must be binary and probabilities in [0, 1]")
    pred = (p >= 0.5).astype(int)
    eps = np.finfo(float).eps
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(np.clip(p, eps, 1 - eps)) + (1-y) * np.log(np.clip(1-p, eps, 1-eps))))
    ece = 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    for i in range(n_bins):
        mask = (p >= bins[i]) & ((p <= bins[i+1]) if i == n_bins - 1 else (p < bins[i+1]))
        if mask.any():
            ece += float(mask.mean() * abs(p[mask].mean() - y[mask].mean()))
    # Rank-based AUC with average ranks for ties.
    positive, negative = int(y.sum()), int((1-y).sum())
    if positive and negative:
        order = np.argsort(p, kind="stable")
        sorted_p = p[order]
        ranks = np.empty(len(p), dtype=float)
        start = 0
        while start < len(p):
            end = start + 1
            while end < len(p) and sorted_p[end] == sorted_p[start]:
                end += 1
            ranks[order[start:end]] = (start + 1 + end) / 2
            start = end
        auc = float((ranks[y == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))
    else:
        auc = float("nan")
    return {"accuracy": float(np.mean(pred == y)), "auc": auc, "log_loss": logloss, "brier": brier, "ece": float(ece)}


def regression_metrics(y_true, prediction, variance_forecast=None) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    if y.ndim != 1 or pred.shape != y.shape or len(y) == 0:
        raise ValueError("y_true and prediction must be non-empty aligned vectors")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("regression values must be finite")
    residual = y - pred
    denom = float(np.sum((y - y.mean()) ** 2))
    out = {"mse": float(np.mean(residual**2)), "r2": float(1.0 - np.sum(residual**2) / denom) if denom > 0 else 0.0}
    if variance_forecast is not None:
        v = np.asarray(variance_forecast, dtype=float)
        if v.shape != y.shape or np.any(v <= 0) or not np.isfinite(v).all():
            raise ValueError("variance_forecast must be positive, finite, and aligned")
        out["qlike"] = float(np.mean(np.log(v) + y**2 / v))
    return out


def block_bootstrap_ci(values: Iterable[float], block_length: int = 10, n_resamples: int = 2000,
                       confidence: float = 0.95, seed: int = 42) -> tuple[float, float]:
    """Percentile CI for a mean using circular moving blocks."""
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0 or block_length < 1 or n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("values, block_length, n_resamples, or confidence are invalid")
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(x.size / block_length)
    offsets = np.arange(block_length)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        starts = rng.integers(0, x.size, size=n_blocks)
        sample = x[(starts[:, None] + offsets) % x.size].ravel()[:x.size]
        means[i] = sample.mean()
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(lo), float(hi)


def diebold_mariano(loss_a, loss_b, horizon: int = 1) -> dict[str, float]:
    """Two-sided Diebold–Mariano comparison with Newey–West variance."""
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("loss vectors must be aligned, finite, and contain at least 3 values")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    d = a - b
    n = len(d)
    centered = d - d.mean()
    lag = min(horizon - 1, n - 1)
    long_run = float(np.dot(centered, centered) / n)
    for k in range(1, lag + 1):
        gamma = float(np.dot(centered[k:], centered[:-k]) / n)
        long_run += 2.0 * (1.0 - k / (lag + 1.0)) * gamma
    if long_run <= 0:
        return {"statistic": 0.0, "p_value": 1.0, "mean_loss_difference": float(d.mean())}
    statistic = float(d.mean() / math.sqrt(long_run / n))
    # Normal approximation; avoids adding a scipy dependency to core metrics.
    p_value = math.erfc(abs(statistic) / math.sqrt(2.0))
    return {"statistic": statistic, "p_value": float(p_value), "mean_loss_difference": float(d.mean())}
