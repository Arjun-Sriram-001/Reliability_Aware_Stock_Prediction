import json

import pandas as pd

from src.data_validation import file_sha256, validate_ohlcv, write_manifest


def _prices():
    return pd.DataFrame({"Open": [10.0, 11.0], "High": [12.0, 13.0], "Low": [9.0, 10.0],
                         "Close": [11.0, 12.0], "Volume": [100, 200]},
                        index=pd.date_range("2025-01-01", periods=2))


def test_ohlcv_contract_accepts_valid_sorted_rows():
    assert validate_ohlcv(_prices()) == []


def test_ohlcv_contract_flags_duplicates_and_bad_prices():
    frame = _prices()
    frame.index = pd.DatetimeIndex(["2025-01-01", "2025-01-01"])
    frame.loc[frame.index[0], "High"] = 8.0
    errors = validate_ohlcv(frame)
    assert "duplicate timestamps" in errors
    assert any("High is below" in message for message in errors)


def test_ohlcv_contract_reports_non_numeric_values_without_raising():
    frame = _prices()
    frame["Close"] = ["invalid", "12"]
    errors = validate_ohlcv(frame)
    assert any("Close contains non-numeric" in message for message in errors)


def test_manifest_records_hash_and_source(tmp_path):
    data = tmp_path / "prices.csv"
    data.write_text("close\n1\n")
    path = tmp_path / "manifest.json"
    manifest = write_manifest([data], path, source="fixture")
    assert manifest["source"] == "fixture"
    assert manifest["pulled_at_utc"] is None
    assert manifest["files"][0]["sha256"] == file_sha256(data)
    assert json.loads(path.read_text())["files"][0]["bytes"] == data.stat().st_size
