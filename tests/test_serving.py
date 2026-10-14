import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.serving import create_app
from src.settings import load_config


def test_api_labels_artifacts_as_historical_not_live(tmp_path):
    predictions = tmp_path / "pred.csv"
    pd.DataFrame([{"date": "2025-01-02", "stock": "ABC.NS", "split": "test", "p_up": 0.6,
                   "calibrated_p_up": 0.55, "reliability_score": 0.52, "uncertainty": 0.1,
                   "vol_20": 0.02, "position_size": 0.03}]).to_csv(predictions, index=False)
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"schema_version": 1}))
    client = TestClient(create_app(predictions, results))
    health = client.get("/health").json()
    prediction = client.get("/predict/abc.ns").json()
    reliability = client.get("/reliability/ABC.NS").json()
    assert health["live_model_available"] is False
    assert prediction["is_live"] is False
    assert prediction["status"] == "historical_replay_only"
    assert prediction["as_of_date"] == "2025-01-02"
    assert prediction["exposure_suggestion"] == pytest.approx(0.005)
    assert reliability["reliability_score"] == pytest.approx(0.52)
    assert client.get("/predict/UNKNOWN").status_code == 404
    assert client.get("/metrics/summary").json()["is_live"] is False


def test_config_environment_override(monkeypatch):
    monkeypatch.setenv("RAPRED_COST_PER_TRADE", "0.003")
    config = load_config("backtest")
    assert config["cost_per_trade"] == pytest.approx(0.003)
    assert config["max_position"] == pytest.approx(0.2)
