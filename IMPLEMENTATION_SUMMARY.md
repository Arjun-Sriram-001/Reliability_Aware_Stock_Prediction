# Implementation Summary

## Delivered

This working copy extends the supplied `dev_v6` project without changing the original ZIP. It adds:

- A pinned `uv.lock`, a hash-exported pip-compatible `requirements.txt`, configuration files, Makefile commands, and GitHub Actions CI.
- Chronological purged walk-forward splits; T1–T4 target utilities; conformal, adaptive-alpha, selective-prediction, bootstrap, and forecast-comparison helpers.
- Improved capped exposure sizing, risk metrics, portfolio gross-exposure controls, distinct benchmarks, and synthetic backtest tests.
- OHLCV contract checks and a SHA-256 manifest for the bundled raw prices; the historical data retrieval timestamp is explicitly recorded as unknown.
- An idempotent hash-checked prediction ledger and a local FastAPI surface that serves archived records only, marked `is_live: false`.
- A Streamlit disclaimer on the single-stock tab, current sizing logic, dynamic gross exposure, YAML-backed settings, a neutral threshold default, and opt-in live web search.
- Model/data cards, current-vs-target architecture, hypotheses, implementation-status audit, and generated `reports/results.json`.
- Removal of the local web-retrieval cache database from the **working copy**; the input ZIP remains untouched.

## Validation

- `make test`: **22 passed**.
- `make lint`: passed for newly added/materially changed core modules and supporting tests/scripts.
- `make typecheck`: passed for the configured validation core.
- `compileall`: passed.
- `make eval`, `make manifest`, and `make backtest`: completed against the bundled artifacts.
- Local Docker build: **not run**; Docker is unavailable in this environment. CI contains a Docker build step.

## Current snapshot (exploratory, not an investable result)

The seven frozen T1 model files contain **3,390 test rows**. Their combined reliability artifact reports **49.35% overall accuracy**; the legacy selected subset reports **47.98% accuracy at 28.41% coverage**. A row-wise random-subset comparison returns **p = 0.852**, but this does not account for time dependence, cross-sectional dependence, or research choices and is not confirmatory evidence.

With the newly capped sizing and configured costs, the historical close-to-close proxy reports a **-0.21%** strategy total return versus **-13.51%** buy-and-hold and **-13.83%** daily equal-weight over the evaluated period. These are retrospective, non-executable comparisons; they do not establish a predictive edge. Full metrics and limitations are in [`reports/results.json`](reports/results.json).

## Not completed

T2/T3/T4 models are **not evaluated**. The full plan's nested purged walk-forward retraining, data-vendor refresh/incremental store, macro/news alignment, formal multiple-testing corrections, per-regime conformal validation, strategy uncertainty/cost-sensitivity bands, live daily scoring, monitoring/alerts, model registry, app modularization, public deployment, and paper/release artifacts remain outstanding. See [`docs/implementation_status.md`](docs/implementation_status.md) for the requirement-by-requirement audit.
