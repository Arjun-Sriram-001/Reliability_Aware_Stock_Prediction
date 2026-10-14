"""Leakage-safe expanding walk-forward splits for time-ordered observations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np


@dataclass(frozen=True)
class PurgedWalkForwardSplit:
    """Generate expanding train windows followed by contiguous test windows.

    ``horizon`` removes training rows whose forward label window can overlap
    the first test observation. ``embargo`` adds an extra pre-test safety gap.
    Since this splitter never trains on observations after a test fold, there
    are no post-test training rows to embargo.
    """

    n_splits: int = 5
    test_size: Optional[int] = None
    min_train_size: int = 100
    horizon: int = 1
    embargo: int = 0

    def __post_init__(self) -> None:
        if self.n_splits < 1:
            raise ValueError("n_splits must be at least 1")
        if self.test_size is not None and self.test_size < 1:
            raise ValueError("test_size must be positive")
        if self.min_train_size < 1:
            raise ValueError("min_train_size must be positive")
        if self.horizon < 0 or self.embargo < 0:
            raise ValueError("horizon and embargo must be non-negative")

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None, times=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(X)
        if n <= 0:
            raise ValueError("X must contain at least one observation")
        if times is not None:
            values = np.asarray(times)
            if len(values) != n:
                raise ValueError("times must have the same length as X")
            if np.any(values[1:] < values[:-1]):
                raise ValueError("times must be sorted in non-decreasing order")

        size = self.test_size or (n // (self.n_splits + 1))
        if size < 1 or size * self.n_splits >= n:
            raise ValueError("Not enough observations for requested walk-forward folds")
        first_test = n - size * self.n_splits
        for fold in range(self.n_splits):
            test_start = first_test + fold * size
            test_stop = min(test_start + size, n)
            train_stop = test_start - self.horizon - self.embargo
            train = np.arange(max(train_stop, 0), dtype=int)
            test = np.arange(test_start, test_stop, dtype=int)
            if len(train) < self.min_train_size:
                raise ValueError(
                    f"Fold {fold + 1} has only {len(train)} training rows; "
                    f"min_train_size={self.min_train_size}"
                )
            yield train, test
