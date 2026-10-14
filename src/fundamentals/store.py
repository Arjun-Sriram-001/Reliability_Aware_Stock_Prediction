"""Local storage for normalized fundamental data and raw artifacts."""
import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Optional
import pandas as pd

from .schema import NormalizedObservation, QualityFlag, PeriodType, ConsolidationType, AuditedStatus

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "fundamentals"
NORMALIZED_DIR = DATA_DIR / "normalized"
RAW_DIR = DATA_DIR / "raw"
INDEX_FILE = DATA_DIR / "artifact_index.json"


def _ensure_dirs():
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)


def _observation_path(symbol: str, fiscal_year: int, period_type: PeriodType, consolidation: ConsolidationType) -> Path:
    safe_symbol = symbol.replace(".", "_")
    return NORMALIZED_DIR / f"{safe_symbol}_FY{fiscal_year}_{period_type.value}_{consolidation.value}.parquet"


def _load_index() -> dict:
    if INDEX_FILE.exists():
        with open(INDEX_FILE, "r") as f:
            return json.load(f)
    return {}


def _save_index(index: dict):
    with open(INDEX_FILE, "w") as f:
        json.dump(index, f, indent=2, default=str)


def save_observations(observations: list[NormalizedObservation]) -> None:
    """Save observations grouped by symbol/fiscal_year/period_type/consolidation."""
    _ensure_dirs()
    if not observations:
        return

    index = _load_index()
    by_key = {}
    for obs in observations:
        key = (obs.symbol, obs.fiscal_year, obs.period_type, obs.consolidation)
        by_key.setdefault(key, []).append(obs)

    for (symbol, fy, ptype, consol), obs_list in by_key.items():
        path = _observation_path(symbol, fy, ptype, consol)
        df = pd.DataFrame([o.to_dict() for o in obs_list])
        df.to_parquet(path, index=False)

        # Update index
        index_key = f"{symbol}|{fy}|{ptype.value}|{consol.value}"
        index[index_key] = {
            "path": str(path.relative_to(DATA_DIR)),
            "symbol": symbol,
            "fiscal_year": fy,
            "period_type": ptype.value,
            "consolidation": consol.value,
            "count": len(obs_list),
            "metrics": [o.metric for o in obs_list],
            "saved_at": datetime.now().isoformat(),
        }

    _save_index(index)


def load_observations(
    symbol: str,
    fiscal_year: Optional[int] = None,
    period_type: Optional[PeriodType] = None,
    consolidation: Optional[ConsolidationType] = None,
) -> list[NormalizedObservation]:
    """Load observations with optional filters."""
    _ensure_dirs()
    index = _load_index()
    results = []

    for key, meta in index.items():
        if meta["symbol"] != symbol:
            continue
        if fiscal_year and meta["fiscal_year"] != fiscal_year:
            continue
        if period_type and meta["period_type"] != period_type.value:
            continue
        if consolidation and meta["consolidation"] != consolidation.value:
            continue

        path = DATA_DIR / meta["path"]
        if path.exists():
            df = pd.read_parquet(path)
            for _, row in df.iterrows():
                results.append(NormalizedObservation.from_dict(row.to_dict()))

    return results


def get_available_periods(symbol: str) -> list[dict]:
    """Return list of available (fiscal_year, period_type, consolidation) for a symbol."""
    index = _load_index()
    periods = []
    for key, meta in index.items():
        if meta["symbol"] == symbol:
            periods.append({
                "fiscal_year": meta["fiscal_year"],
                "period_type": meta["period_type"],
                "consolidation": meta["consolidation"],
                "count": meta["count"],
                "metrics": meta["metrics"],
            })
    return sorted(periods, key=lambda x: (x["fiscal_year"], x["period_type"], x["consolidation"]))


def save_raw_artifact(symbol: str, fiscal_year: int, period_type: PeriodType, filename: str, content: bytes) -> Path:
    """Save raw source file (PDF, XBRL, HTML) and return path."""
    _ensure_dirs()
    safe_symbol = symbol.replace(".", "_")
    subdir = RAW_DIR / safe_symbol / f"FY{fiscal_year}" / period_type.value
    subdir.mkdir(parents=True, exist_ok=True)
    path = subdir / filename
    with open(path, "wb") as f:
        f.write(content)
    return path


def get_raw_artifacts(symbol: str, fiscal_year: Optional[int] = None) -> list[Path]:
    """List raw artifact files for a symbol."""
    safe_symbol = symbol.replace(".", "_")
    base = RAW_DIR / safe_symbol
    if not base.exists():
        return []
    if fiscal_year:
        base = base / f"FY{fiscal_year}"
    return list(base.rglob("*"))


def get_fundamentals_dataframe(
    symbol: str,
    period_type: PeriodType = PeriodType.ANNUAL,
    consolidation: ConsolidationType = ConsolidationType.CONSOLIDATED,
    as_of_date: Optional[date] = None,
) -> pd.DataFrame:
    """
    Return a pivoted DataFrame: rows=fiscal_year, columns=metrics.
    Filters by filed_at <= as_of_date if provided (point-in-time).
    """
    obs = load_observations(symbol, period_type=period_type, consolidation=consolidation)
    if as_of_date:
        obs = [o for o in obs if o.filed_at and o.filed_at <= as_of_date]

    if not obs:
        return pd.DataFrame()

    rows = []
    for o in obs:
        rows.append({
            "fiscal_year": o.fiscal_year,
            "metric": o.metric,
            "value": o.value,
            "unit": o.unit,
            "period_end": o.period_end,
            "filed_at": o.filed_at,
            "source_url": o.source_url,
            "quality_flag": o.quality_flag.value,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Pivot: fiscal_year x metric
    pivot = df.pivot_table(
        index="fiscal_year",
        columns="metric",
        values="value",
        aggfunc="first"
    ).sort_index()

    # Add metadata columns
    meta = df.drop_duplicates("fiscal_year").set_index("fiscal_year")[
        ["period_end", "filed_at", "source_url", "quality_flag"]
    ]
    result = pivot.join(meta)
    return result


def get_latest_fundamentals(
    symbol: str,
    period_type: PeriodType = PeriodType.ANNUAL,
    consolidation: ConsolidationType = ConsolidationType.CONSOLIDATED,
    as_of_date: Optional[date] = None,
) -> Optional[pd.Series]:
    """Get the most recent fundamental observation for a symbol."""
    df = get_fundamentals_dataframe(symbol, period_type, consolidation, as_of_date)
    if df.empty:
        return None
    return df.iloc[-1]


# Data versioning for cache invalidation
DATA_VERSION_FILE = DATA_DIR / "data_version.txt"


def get_data_version() -> str:
    """Get current data version (timestamp of last write)."""
    if DATA_VERSION_FILE.exists():
        return DATA_VERSION_FILE.read_text().strip()
    return "0"


def bump_data_version():
    DATA_VERSION_FILE.write_text(datetime.now().isoformat())


def clear_cache():
    """Clear all cached data (for development)."""
    import shutil
    if NORMALIZED_DIR.exists():
        shutil.rmtree(NORMALIZED_DIR)
    if RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)
    if INDEX_FILE.exists():
        INDEX_FILE.unlink()
    if DATA_VERSION_FILE.exists():
        DATA_VERSION_FILE.unlink()
    _ensure_dirs()