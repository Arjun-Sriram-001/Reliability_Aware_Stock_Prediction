# Reliability-Aware Stock Prediction

A research prototype for measuring **when financial ML predictions are unreliable** and evaluating conservative, uncertainty-aware exposure sizing. It is an educational/research tool—not investment advice, a trading system, or evidence of alpha.

## Current evidence

The archive contains frozen one-day direction predictions for seven models and five NSE stocks. The reproducible summary is [`reports/results.json`](reports/results.json); it is regenerated from the bundled prediction and feature artifacts, rather than hand-maintained metric claims. The current summary reports 3,390 test rows, accuracy close to chance, and no dependable improvement from the existing reliability filter. T2/T3/T4 model results are marked **not evaluated** because the archive contains no forecasts for those targets.

The local API deliberately serves only **historical test artifacts** and returns `is_live: false`. It does not load a production model, fetch current market data, or provide current-day predictions. The backtest uses next-session close-to-close returns because executable next-open price data are not wired in; see [`docs/implementation_status.md`](docs/implementation_status.md) for the remaining gaps against the full plan.

## Quick start

Requires Python 3.11 or 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked --group dev --extra serving
make test
make lint
make typecheck
make eval
```

`make eval` writes `reports/results.json` from the frozen files already in the repo. It does not download data or retrain models.

### Run the local historical-artifact API

```bash
uv run --locked --extra serving uvicorn src.serving:app --host 127.0.0.1 --port 8000
```

Available routes: `/health`, `/predict/{ticker}`, `/reliability/{ticker}`, and `/metrics/summary`. The service is intended for local evaluation only; all responses distinguish archived test outputs from live forecasts.

### Run the Streamlit app

```bash
uv run --locked --extra app python -m streamlit run app/app.py
```

### Download data or retrain (optional, not required for the frozen evaluation)

```bash
uv sync --locked --extra training
make data
make train
```

The training and data-download paths were not run as part of the offline validation described in this update. They may require network access and substantial compute.

## Project structure

- `src/` — existing feature, model, reliability, risk, data, and assistant modules, plus validation, conformal, selective, API, and prediction-log utilities.
- `config/` — versioned YAML defaults for models, reliability, and backtesting.
- `tests/` — unit, integration, data-contract, API, and leakage checks.
- `scripts/generate_results.py` — computes the canonical historical results artifact.
- `reports/results.json` — current generated metrics and limitations.
- `uv.lock` / `requirements.txt` — locked environment and pip-compatible hash export.

## Research and safety notes

- The current universe is five surviving large-cap NSE constituents; survivorship bias is not corrected.
- Existing training uses a single chronological train/validation/test split. Purged walk-forward utilities are available, but the current frozen forecasts have not been regenerated through nested walk-forward evaluation.
- The meta-model and filter remain exploratory. The row-wise random-subset p-value in `results.json` does not account for serial/cross-sectional dependence and is not confirmatory evidence.
- Position sizes are hypothetical exposure inputs only. No trades are placed or routed.
- Public deployment, scheduled live forecasts, market-data refresh, MLflow model registry, and alert delivery are not enabled.

## Licensing and authorship

The original archive did not include a license or Git history. Preserve the original ZIP as the authoritative unmodified source and establish licensing/authorship terms before public redistribution.

## About
A reliability-aware stock prediction system that estimates how trustworthy each forecast is, not just the predicted price.

ARJUN
ASVITHA
