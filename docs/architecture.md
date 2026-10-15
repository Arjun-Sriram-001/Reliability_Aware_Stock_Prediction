# Architecture

## Current local flow

```mermaid
flowchart LR
  A[Bundled OHLCV CSVs] --> B[Existing feature pipeline]
  B --> C[Existing T1 model prediction CSVs]
  C --> D[Existing reliability/meta-model CSV]
  D --> E[Risk sizing and historical backtest]
  C --> F[Historical-only FastAPI]
  D --> G[Streamlit research app]
  C --> H[Results generator]
  E --> H
  H --> I[reports/results.json]
```

The archive remains structured around `src/` and a single Streamlit application file. Existing models and data are preserved. Added modules provide validation, target definitions, chronological splits, conformal/selective metrics, local API schemas, and an append-only prediction ledger.

## Important boundary

The FastAPI service reads archived test predictions and the generated summary only. It does not load an MLflow model, query current prices, or emit a live forecast. Every response is marked `is_live: false`. Docker Compose maps the API to loopback only (`127.0.0.1`).

## Intended but not yet implemented production flow

```mermaid
flowchart LR
  A[Point-in-time market data] --> B[Schema validation and manifest]
  B --> C[Parquet feature store]
  C --> D[Purged nested walk-forward training]
  D --> E[Model registry and reliability calibration]
  E --> F[FastAPI current prediction service]
  F --> G[Append-only forward log]
  G --> H[Next-session scoring and drift monitoring]
  F --> I[Streamlit service-oriented dashboard]
  H --> J[Coverage/quality alerts]
```

This target flow requires further implementation, data validation, review, and deployment configuration. It is not currently running.
