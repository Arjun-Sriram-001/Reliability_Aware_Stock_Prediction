"""Input data contract checks and content-manifest helpers."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_OHLCV = ("Open", "High", "Low", "Close", "Volume")


def validate_ohlcv(frame: pd.DataFrame, *, require_sorted: bool = True) -> list[str]:
    """Return human-readable contract violations for one ticker's price frame."""
    errors: list[str] = []
    missing = [column for column in REQUIRED_OHLCV if column not in frame.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]
    if frame.empty:
        return ["data frame is empty"]
    index = pd.DatetimeIndex(frame.index)
    if index.has_duplicates:
        errors.append("duplicate timestamps")
    if require_sorted and not index.is_monotonic_increasing:
        errors.append("timestamps are not monotonically increasing")
    values = frame.loc[:, REQUIRED_OHLCV]
    if values.isna().any().any():
        errors.append("OHLCV contains missing values")
    for column in ("Open", "High", "Low", "Close"):
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.isna().any() or (numeric <= 0).any():
            errors.append(f"{column} contains non-numeric or non-positive values")
    volume = pd.to_numeric(frame["Volume"], errors="coerce")
    if volume.isna().any() or (volume < 0).any():
        errors.append("Volume contains non-numeric or negative values")
    numeric = frame.loc[:, REQUIRED_OHLCV].apply(pd.to_numeric, errors="coerce")
    high = numeric[["Open", "Low", "Close"]].max(axis=1)
    low = numeric[["Open", "High", "Close"]].min(axis=1)
    if (numeric["High"] < high).fillna(False).any():
        errors.append("High is below Open, Low, or Close")
    if (numeric["Low"] > low).fillna(False).any():
        errors.append("Low is above Open, High, or Close")
    return errors


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    paths: list[str | Path],
    output: str | Path,
    source: str,
    pulled_at_utc: str | None = None,
) -> dict[str, Any]:
    """Write source, pull time, file sizes, and content hashes for raw artifacts."""
    entries = []
    for raw_path in paths:
        path = Path(raw_path)
        entries.append({"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)})
    manifest = {
        "source": source,
        "pulled_at_utc": pulled_at_utc,
        "manifest_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": entries,
    }
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
