"""Local API surface for historical artifacts; never labels them as live."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.risk import compute_position_size
from src.settings import load_config

ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = "Research and education only. Historical model output, not investment advice or a live forecast."
BACKTEST_CONFIG = load_config("backtest")
RELIABILITY_CONFIG = load_config("reliability")


def _exposure(row: pd.Series) -> float:
    return compute_position_size(
        float(row["reliability_score"]),
        float(row.get("uncertainty", 0.0)),
        float(row.get("vol_20", 0.0)),
        float(row.get("calibrated_p_up", row["p_up"])),
        max_position=BACKTEST_CONFIG["max_position"],
        target_vol=BACKTEST_CONFIG["target_annual_volatility"],
        kelly_fraction=BACKTEST_CONFIG["kelly_fraction"],
        uncertainty_cap=RELIABILITY_CONFIG["uncertainty_cap"],
    )


class PredictionResponse(BaseModel):
    ticker: str
    as_of_date: str
    target_date: Optional[str] = None
    p_up: float
    calibrated_p_up: float
    conformal_set: Optional[list[int]] = None
    reliability_score: float
    exposure_suggestion: float
    model_version: str
    data_timestamp: str
    disclaimer: str = DISCLAIMER
    is_live: bool = False
    status: str = "historical_replay_only"


class ReliabilityResponse(BaseModel):
    ticker: str
    as_of_date: str
    reliability_score: float
    uncertainty: float
    volatility_20d: float
    exposure_suggestion: float
    model_version: str
    disclaimer: str = DISCLAIMER
    is_live: bool = False
    status: str = "historical_replay_only"


def create_app(prediction_path: str | Path | None = None, results_path: str | Path | None = None) -> FastAPI:
    """Create API bound to provided prediction/result artifacts or repo defaults."""
    predictions = Path(prediction_path) if prediction_path else ROOT / "data/predictions/final_test_with_reliability.csv"
    results = Path(results_path) if results_path else ROOT / "reports/results.json"
    api = FastAPI(title="Reliability-Aware Stock Prediction API", version="0.1.0")

    def load_predictions() -> pd.DataFrame:
        if not predictions.exists():
            raise HTTPException(status_code=503, detail="Historical prediction artifact is unavailable")
        frame = pd.read_csv(predictions, parse_dates=["date"])
        if "split" in frame:
            frame = frame.loc[frame["split"].eq("test")]
        return frame

    @api.get("/health")
    def health() -> dict[str, object]:
        artifact_available = predictions.exists()
        return {"status": "ok" if artifact_available else "degraded",
                "historical_artifact_available": artifact_available,
                "live_model_available": False,
                "disclaimer": DISCLAIMER}

    @api.get("/predict/{ticker}", response_model=PredictionResponse)
    def predict(ticker: str) -> PredictionResponse:
        frame = load_predictions()
        matches = frame.loc[frame["stock"].astype(str).str.upper().eq(ticker.upper())]
        if matches.empty:
            raise HTTPException(status_code=404, detail=f"No archived test predictions for ticker {ticker}")
        row = matches.sort_values("date").iloc[-1]
        return PredictionResponse(
            ticker=str(row["stock"]), as_of_date=pd.Timestamp(row["date"]).date().isoformat(),
            p_up=float(row["p_up"]), calibrated_p_up=float(row.get("calibrated_p_up", row["p_up"])),
            reliability_score=float(row["reliability_score"]), exposure_suggestion=_exposure(row),
            model_version="frozen-test-artifact-v6", data_timestamp=pd.Timestamp(row["date"]).isoformat())

    @api.get("/reliability/{ticker}", response_model=ReliabilityResponse)
    def reliability(ticker: str) -> ReliabilityResponse:
        frame = load_predictions()
        matches = frame.loc[frame["stock"].astype(str).str.upper().eq(ticker.upper())]
        if matches.empty:
            raise HTTPException(status_code=404, detail=f"No archived test predictions for ticker {ticker}")
        row = matches.sort_values("date").iloc[-1]
        return ReliabilityResponse(
            ticker=str(row["stock"]), as_of_date=pd.Timestamp(row["date"]).date().isoformat(),
            reliability_score=float(row["reliability_score"]), uncertainty=float(row.get("uncertainty", 0.0)),
            volatility_20d=float(row.get("vol_20", 0.0)), exposure_suggestion=_exposure(row),
            model_version="frozen-test-artifact-v6")

    @api.get("/metrics/summary")
    def metrics_summary() -> dict[str, object]:
        if not results.exists():
            raise HTTPException(status_code=503, detail="Run scripts/generate_results.py to create the historical summary")
        payload = json.loads(results.read_text(encoding="utf-8"))
        return {"status": "historical_test_summary", "is_live": False, "results": payload,
                "disclaimer": DISCLAIMER}

    return api


app = create_app()
