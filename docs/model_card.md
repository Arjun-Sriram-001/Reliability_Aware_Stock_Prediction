# Model Card: Reliability-Aware Stock Prediction

## Summary

This project is a financial-machine-learning research prototype. It compares classical classifiers and recurrent neural networks for next-session stock direction, and explores calibration, ensemble disagreement, selective prediction, and exposure sizing.

## Intended use

- Educational and research analysis of uncertainty/reliability methods.
- Reproducible examination of the project's frozen historical outputs.
- No personalized advice, order generation, brokerage integration, or claim of investable performance.

## Models and targets

The archived artifacts contain predictions from LR, SVM, RF, MLP, LSTM, GRU, and attention-GRU models for T1 (next-session direction). `src/targets.py` defines T1 through T4, but only T1 has frozen model forecasts. T2/T3/T4 results must be treated as unavailable until models are trained and evaluated out of sample.

## Data and evaluation

The test artifacts cover five current NSE constituents and are based on the bundled historical CSVs. The current model files use a single chronological train/validation/test split; the newly added purged expanding splitter is not yet used to regenerate the archived predictions. Results, intervals, and explicit data limitations are in [`../reports/results.json`](../reports/results.json).

## Performance and reliability

Available one-day direction results are close to chance. In the frozen test sample, the legacy reliability filter did not show a dependable advantage over row-wise random subsets. The p-value in `results.json` is exploratory: it does not account for serial correlation, cross-sectional dependence, or all research choices and must not be described as confirmatory evidence.

Split-conformal helpers are implemented and unit-tested but have not yet been evaluated on the project's full rolling test stream or under regime shifts. The included ACI class updates its nominal alpha controller; it does not guarantee coverage under arbitrary financial non-stationarity.

## Limitations and risks

- Survivorship bias: only five current large-cap constituents; historical index membership is unavailable.
- Single-market, historical period, limited sample of regimes.
- Potential distribution shift and data-source revisions.
- No nested purged walk-forward training, SPA/Reality Check, or deflated Sharpe analysis yet.
- Backtest uses next-session close-to-close returns and omits next-open execution, impact, and full transaction costs.
- Position sizes are hypothetical research outputs, not recommendations.

## Versioning

Model artifacts in the archive are frozen historical predictions and are not a model-registry release. Local API responses carry `model_version="frozen-test-artifact-v6"` and `is_live=false` to prevent confusion with current production predictions.
