# Current Project Documentation

## Scope and evidence

This document describes the stock-prediction project extracted from the user-supplied `dev_v6` ZIP and the local research utilities added alongside it. The original ZIP remains unmodified. The archive has no `.git` history; `commit.log` is preserved as project context, not treated as authoritative version control.

**Use [`reports/results.json`](reports/results.json) as the canonical source for generated numeric results.** Older figures embedded in this document and in `commit.log` conflicted, so they have been removed from this summary. The generated file records the exact input artifacts, date range, model metrics, block-bootstrap intervals, limitations, and current backtest results.

The historical evaluation in the archive contains **3,390 test rows** across five NSE tickers. The direction predictions are near chance; the reliability filter's reported row-wise random-subset comparison is exploratory and not adjusted for time-series or cross-sectional dependence. T2, T3, and T4 are implemented as target-generation utilities but have not been trained or evaluated.

## Existing project modules

- `src/data.py`: yfinance historical data download for five NSE equities.
- `src/features.py`, `src/prep.py`: technical features, one-day direction labels, and sequential inputs.
- `src/models_classical.py`, `src/models_dl.py`, `src/attention.py`: logistic regression/SVM/random forest/MLP and GRU/LSTM/attention-GRU model code.
- `src/reliability.py`: Platt scaling, ensemble disagreement, context features, correctness meta-model, and legacy `TRADE` output (retained for compatibility).
- `src/risk.py`: continuous hypothetical sizing, risk metrics, portfolio limits, and detailed historical backtest utilities.
- `src/backtest.py`: command-line wrapper for bundled predictions.
- `app/app.py`: existing Streamlit research app, with portfolio, single-stock, P&L, diagnostics, fundamentals, and assistant tabs.
- `src/fundamentals/`, `src/assistant/`: optional fundamentals and research-assistant code retained from the original archive.

## Added research and engineering utilities

- `src/splits.py`: expanding walk-forward splits with a pre-test purge/embargo gap.
- `src/targets.py`: T1 next-session direction, T2 five-session direction, T3 next-five-session realized volatility, and T4 cross-sectional top/bottom tercile labels.
- `src/conformal.py`: split-conformal binary prediction sets, regression intervals, and an adaptive alpha controller.
- `src/selective.py`: risk-coverage curves and AURC.
- `src/validation_metrics.py`: classification/regression metrics, moving-block bootstrap intervals, and a Diebold–Mariano test using a normal approximation.
- `src/data_validation.py`: OHLCV checks, SHA-256 helper, and manifest writer.
- `src/prediction_log.py`: idempotent append-only JSONL records with row-hash verification.
- `src/serving.py`: local FastAPI endpoints serving the archived historical test artifacts, always marked `is_live: false`.
- `scripts/generate_results.py`: computes the canonical `reports/results.json` from frozen project data.

## Setup and checks

Use Python 3.11 or 3.12 and `uv`:

```bash
uv sync --locked --group dev --extra serving
make test
make lint
make typecheck
make eval
```

The compatibility `requirements.txt` is exported with hashes from `uv.lock`. Data download and model training require the `training` extra and were not run during offline validation.

## Interpretation boundaries

The API and UI are not an execution system. Historical records do not establish a live forecast. The current backtest is a close-to-close proxy, not a next-open execution simulation; the five-stock universe contains survivorship bias; and the available single holdout is not a substitute for nested purged walk-forward results. See [`docs/implementation_status.md`](docs/implementation_status.md), [`docs/model_card.md`](docs/model_card.md), and [`docs/data_card.md`](docs/data_card.md).
