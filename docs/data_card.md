# Data Card: Reliability-Aware Stock Prediction

## Sources and contents

The project archive contains historical OHLCV CSVs in `data/raw/`, engineered technical features in `data/processed/features.csv`, model prediction CSVs in `data/predictions/`, and sample fundamental parquet artifacts. `src/data.py` identifies yfinance as the historical-price provider. `data_manifest.json` records content hashes and explicitly marks the original retrieval time as unknown; `src/data_validation.py` provides OHLCV checks and manifest generation.

## Universe and period

Five current NSE-listed stocks are included: RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, and ICICIBANK.NS. The raw-data download script spans 2015 through the configured exclusive end date in October 2026; exact prediction test bounds are recorded in [`../reports/results.json`](../reports/results.json).

## Processing and labels

Features use price/volume history up to the current observation. T1 labels compare the next close to the current close. The new target utility defines T2 five-session direction, T3 next-five-session realized volatility, and T4 cross-sectional top/bottom terciles. No US-market or other exogenous series are included, so the US/NSE close-alignment rule is not currently applicable.

## Quality checks

The baseline alignment script reported no label mismatches in the archived prediction files against the bundled raw closes. New tests check feature invariance when future rows are removed, forward label alignment, duplicate timestamps, OHLCV ranges, and manifest hashes. These checks do not validate yfinance revisions, corporate-action completeness, exchange holidays, or point-in-time historical index constituents.

## Known limitations

- Survivorship bias from using today's five tickers.
- No historical Nifty constituent membership.
- Original retrieval timestamp is unavailable; the manifest generation timestamp is not a substitute for it.
- Manifest generation is not yet wired into every ingestion run.
- No incremental parquet feature store, macro data, or timestamp-gated news.
- Features and model predictions are frozen artifacts; they are not a live data feed.
