# Pre-registered Reliability Hypotheses

**Version:** 1.0 — 2026-10-14

These hypotheses are registered for future purged walk-forward experiments. Existing frozen test outputs and the initial implementation smoke checks are **exploratory** and must not be counted as confirmatory evidence for these hypotheses. Report refuted and inconclusive outcomes as well as supported ones.

- **H1 — T1 direction:** On next-session direction, no reliability method materially beats random abstention after time-series-aware uncertainty and multiplicity are considered.
- **H2 — T3 volatility:** Higher conformal interval width and regime-risk indicators are positively associated with realized forecast error on the five-session volatility target.
- **H3 — adaptive coverage:** Adaptive conformal inference keeps rolling empirical coverage closer to its nominal level than static split conformal through prespecified regime shifts; report per-fold and per-regime coverage error.
- **H4 — risk control:** Abstention during prespecified high-disagreement regimes reduces maximum drawdown in a volatility-targeted hypothetical strategy without asserting a directional-accuracy improvement.

## Required analysis before any confirmatory claim

1. Freeze data cutoffs, target definitions, folds, embargo, costs, and method settings before scoring.
2. Use purged expanding walk-forward folds; fit scalers, calibrators, and thresholds only on permitted training/calibration windows.
3. Report per-fold metrics and block-bootstrap confidence intervals.
4. Use a predeclared random-abstention comparison and a time-series-aware permutation/bootstrap scheme.
5. Record the number of tried configurations; apply a suitable multiple-testing / data-snooping correction.
6. Keep an immutable forward record separate from retrospective backtests.
