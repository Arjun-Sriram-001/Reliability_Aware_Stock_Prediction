"""SHAP-based model explanations for saved predictions."""
import os
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import date
from typing import Optional, List
from pathlib import Path

import shap
import joblib
import torch

from src.models_dl import RNNClassifier, predict_proba
from src.attention import AttnGRU, explain as attn_explain
from src.prep import build_all


MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
PREDICTIONS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "predictions"
EXPLANATIONS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "explanations"
EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class FeatureAttribution:
    feature: str
    day: int  # 0 = t-19 (oldest), 19 = t-0 (latest)
    shap_value: float
    raw_value: float
    feature_name: str  # e.g., "rsi_14"


@dataclass
class ExplanationResult:
    model_name: str
    model_version: str
    prediction_date: date
    background_sample: str  # description of background data used
    top_contributors: List[FeatureAttribution]
    method_name: str
    caveats: List[str]
    base_prediction: float  # model's raw output
    shap_expected_value: float


def load_background_data(model_type: str, n_samples: int = 100) -> np.ndarray:
    """Load background data for SHAP from training set."""
    data, cols, _ = build_all(T=20)
    X_train = data["train"]["X"]

    if len(X_train) > n_samples:
        idx = np.random.choice(len(X_train), n_samples, replace=False)
        X_bg = X_train[idx]
    else:
        X_bg = X_train

    return X_bg, cols


def explain_tree_model(
    symbol: str,
    prediction_date: date,
    model_name: str = "RF",
    background: str = "train",
) -> ExplanationResult:
    """Explain a tree-based model (RF) using SHAP TreeExplainer."""
    # Load model
    model_path = PREDICTIONS_DIR.parent.parent / "models" / f"{model_name}.joblib"
    if not model_path.exists():
        # Try to find saved model
        model_path = MODELS_DIR / f"{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model {model_name} not found at {model_path}")

    model = joblib.load(model_path)

    # Load the prediction data for this symbol/date
    pred_df = pd.read_csv(PREDICTIONS_DIR / f"{model_name}.csv", parse_dates=["date"])
    pred_row = pred_df[
        (pred_df["stock"] == symbol) &
        (pred_df["date"] == pd.Timestamp(prediction_date)) &
        (pred_df["split"] == "test")
    ]

    if len(pred_row) == 0:
        raise ValueError(f"No prediction found for {symbol} on {prediction_date}")

    # Need to get the feature vector for this prediction
    # This requires the original feature engineering pipeline
    from src.features import add_features, add_target
    import yfinance as yf

    # For now, use background data approach
    X_bg, feature_names = load_background_data(model_name)

    # Create TreeExplainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_bg)

    # For binary classification, shap_values is list of [class_0, class_1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Class 1 (UP)

    # Mean absolute SHAP values per feature
    mean_shap = np.abs(shap_values).mean(axis=0)

    # Get top contributors
    top_idx = np.argsort(mean_shap)[-10:][::-1]
    top_contributors = []
    for idx in top_idx:
        top_contributors.append(FeatureAttribution(
            feature=feature_names[idx],
            day=-1,  # Not day-specific for classical models
            shap_value=float(mean_shap[idx]),
            raw_value=float(X_bg[:, idx].mean()),
            feature_name=feature_names[idx],
        ))

    return ExplanationResult(
        model_name=model_name,
        model_version="1.0",
        prediction_date=prediction_date,
        background_sample=f"train_set_{len(X_bg)}_samples",
        top_contributors=top_contributors,
        method_name="SHAP TreeExplainer",
        caveats=[
            "SHAP values describe model associations, not causal effects",
            "Correlated technical indicators may share/redistribute attribution",
            "Background sample: training data (may not match prediction-time distribution)",
        ],
        base_prediction=float(pred_row["p_up"].iloc[0]),
        shap_expected_value=float(explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value),
    )


def explain_linear_model(
    symbol: str,
    prediction_date: date,
    model_name: str = "LR",
    background: str = "train",
) -> ExplanationResult:
    """Explain a linear model using SHAP LinearExplainer."""
    model_path = MODELS_DIR / f"{model_name}.joblib"
    if not model_path.exists():
        model_path = PREDICTIONS_DIR.parent.parent / "models" / f"{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model {model_name} not found")

    model = joblib.load(model_path)

    X_bg, feature_names = load_background_data(model_name)

    # LinearExplainer needs model and masker (background)
    explainer = shap.LinearExplainer(model, X_bg, feature_dependence="independent")
    shap_values = explainer.shap_values(X_bg)

    mean_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_shap)[-10:][::-1]

    top_contributors = []
    for idx in top_idx:
        top_contributors.append(FeatureAttribution(
            feature=feature_names[idx],
            day=-1,
            shap_value=float(mean_shap[idx]),
            raw_value=float(X_bg[:, idx].mean()),
            feature_name=feature_names[idx],
        ))

    return ExplanationResult(
        model_name=model_name,
        model_version="1.0",
        prediction_date=prediction_date,
        background_sample=f"train_set_{len(X_bg)}_samples",
        top_contributors=top_contributors,
        method_name="SHAP LinearExplainer",
        caveats=[
            "SHAP values describe model associations, not causal effects",
            "Linear model assumes feature independence in this explainer",
            "Background sample: training data",
        ],
        base_prediction=0.0,  # Would need to load actual prediction
        shap_expected_value=float(explainer.expected_value),
    )


def explain_dl_model(
    symbol: str,
    prediction_date: date,
    model_name: str = "gru",
    background: str = "train",
) -> ExplanationResult:
    """Explain a deep learning model using SHAP DeepExplainer or KernelExplainer."""
    data, cols, _ = build_all(T=20)
    X_test = data["test"]["X"]
    test_dates = data["test"]["date"]
    test_stocks = data["test"]["stock"]

    # Find the index for this symbol/date
    mask = (np.array(test_stocks) == symbol) & (np.array([d.date() for d in test_dates]) == prediction_date)
    indices = np.where(mask)[0]

    if len(indices) == 0:
        raise ValueError(f"No test sample found for {symbol} on {prediction_date}")

    idx = indices[0]
    X_sample = X_test[idx:idx+1]  # Shape: (1, T, F)

    # Load model
    if model_name in ["gru", "lstm"]:
        model = RNNClassifier(len(cols), hidden=64, layers=1, dropout=0.3, cell=model_name)
        model_path = MODELS_DIR / f"{model_name}.pt"
        if model_path.exists():
            model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
    elif model_name == "attn_gru":
        model = AttnGRU(len(cols), hidden=64, dropout=0.3)
        model_path = MODELS_DIR / "attn_gru.pt"
        if model_path.exists():
            model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
    else:
        raise ValueError(f"Unknown DL model: {model_name}")

    # Get background data
    X_bg, feature_names = load_background_data(model_name, n_samples=50)

    try:
        # Try DeepExplainer for GRU/LSTM
        if model_name in ["gru", "lstm"]:
            # Wrap model for SHAP
            def model_forward(x):
                return predict_proba(model, x)

            # Use KernelExplainer (model-agnostic) as fallback
            explainer = shap.KernelExplainer(model_forward, X_bg[:20])
            shap_values = explainer.shap_values(X_sample, nsamples=100)
        else:
            # For AttnGRU, use attention weights as proxy
            p, alpha, beta = attn_explain(model, X_sample)
            # Aggregate attention over time
            mean_alpha = alpha.mean(axis=1).squeeze()  # (F,)
            top_idx = np.argsort(mean_alpha)[-10:][::-1]

            top_contributors = []
            for idx in top_idx:
                top_contributors.append(FeatureAttribution(
                    feature=feature_names[idx],
                    day=-1,
                    shap_value=float(mean_alpha[idx]),
                    raw_value=float(X_sample[0, -1, idx]),  # Last day value
                    feature_name=feature_names[idx],
                ))

            return ExplanationResult(
                model_name=model_name,
                model_version="1.0",
                prediction_date=prediction_date,
                background_sample="attention_weights",
                top_contributors=top_contributors,
                method_name="Attention weights (not SHAP)",
                caveats=[
                    "Attention weights show where model looked, not feature importance",
                    "Not validated as causal explanation",
                    "Input attention (alpha) aggregated over 20 days",
                ],
                base_prediction=float(p[0]),
                shap_expected_value=0.5,
            )

    except Exception as e:
        # Fallback: use model-agnostic KernelExplainer
        def model_forward(x):
            return predict_proba(model, x).flatten()

        explainer = shap.KernelExplainer(model_forward, X_bg[:10])
        shap_values = explainer.shap_values(X_sample, nsamples=50)

        # shap_values shape: (1, T, F) or (1, F)
        if shap_values.ndim == 3:
            mean_shap = np.abs(shap_values).mean(axis=1).squeeze()  # Average over time
        else:
            mean_shap = np.abs(shap_values).squeeze()

        top_idx = np.argsort(mean_shap)[-10:][::-1]
        top_contributors = []
        for idx in top_idx:
            top_contributors.append(FeatureAttribution(
                feature=feature_names[idx],
                day=-1,
                shap_value=float(mean_shap[idx]),
                raw_value=float(X_sample[0, -1, idx]),
                feature_name=feature_names[idx],
            ))

        return ExplanationResult(
            model_name=model_name,
            model_version="1.0",
            prediction_date=prediction_date,
            background_sample=f"train_set_{len(X_bg)}_samples",
            top_contributors=top_contributors,
            method_name="SHAP KernelExplainer (fallback)",
            caveats=[
                "SHAP values describe model associations, not causal effects",
                "KernelExplainer is approximate; results may vary",
                "Background sample: training data (limited to 10 samples for speed)",
                f"Explainer error: {str(e)}",
            ],
            base_prediction=0.0,
            shap_expected_value=float(explainer.expected_value),
        )


def explain_prediction(
    symbol: str,
    prediction_date: date,
    model_name: str,
    background: str = "train",
) -> ExplanationResult:
    """
    Main entry point for model explanations.
    Routes to appropriate explainer based on model type.
    """
    model_name_lower = model_name.lower()

    if model_name_lower in ["rf", "randomforest", "random_forest"]:
        return explain_tree_model(symbol, prediction_date, "RF", background)
    elif model_name_lower in ["lr", "logisticregression", "logistic_regression"]:
        return explain_linear_model(symbol, prediction_date, "LR", background)
    elif model_name_lower in ["svm", "svc"]:
        return explain_linear_model(symbol, prediction_date, "SVM", background)
    elif model_name_lower in ["mlp"]:
        return explain_linear_model(symbol, prediction_date, "MLP", background)
    elif model_name_lower in ["gru", "lstm", "attn_gru"]:
        return explain_dl_model(symbol, prediction_date, model_name_lower, background)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def save_explanation(result: ExplanationResult, output_dir: Path = None):
    """Save explanation to JSON."""
    if output_dir is None:
        output_dir = EXPLANATIONS_DIR

    filename = f"{result.model_name}_{result.prediction_date}_{symbol.replace('.', '_')}.json"
    path = output_dir / filename

    data = {
        "model_name": result.model_name,
        "model_version": result.model_version,
        "prediction_date": result.prediction_date.isoformat(),
        "background_sample": result.background_sample,
        "top_contributors": [
            {
                "feature": c.feature,
                "day": c.day,
                "shap_value": c.shap_value,
                "raw_value": c.raw_value,
                "feature_name": c.feature_name,
            }
            for c in result.top_contributors
        ],
        "method_name": result.method_name,
        "caveats": result.caveats,
        "base_prediction": result.base_prediction,
        "shap_expected_value": result.shap_expected_value,
    }

    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    return path


def load_explanation(symbol: str, prediction_date: date, model_name: str) -> Optional[ExplanationResult]:
    """Load saved explanation."""
    filename = f"{model_name}_{prediction_date}_{symbol.replace('.', '_')}.json"
    path = EXPLANATIONS_DIR / filename

    if not path.exists():
        return None

    with open(path, "r") as f:
        data = json.load(f)

    return ExplanationResult(
        model_name=data["model_name"],
        model_version=data["model_version"],
        prediction_date=date.fromisoformat(data["prediction_date"]),
        background_sample=data["background_sample"],
        top_contributors=[
            FeatureAttribution(**c) for c in data["top_contributors"]
        ],
        method_name=data["method_name"],
        caveats=data["caveats"],
        base_prediction=data["base_prediction"],
        shap_expected_value=data["shap_expected_value"],
    )


def precompute_explanations(models: List[str] = None, n_samples: int = 20):
    """Precompute explanations for all test predictions."""
    if models is None:
        models = ["RF", "LR", "gru", "attn_gru"]

    from src.reliability import build_reliability
    # Get test predictions
    final = pd.read_csv(PREDICTIONS_DIR / "final_test_with_reliability.csv", parse_dates=["date"])
    test_preds = final[final["split"] == "test"]

    for model in models:
        for _, row in test_preds.iterrows():
            symbol = row["stock"]
            pred_date = row["date"].date()

            try:
                existing = load_explanation(symbol, pred_date, model)
                if existing:
                    continue

                result = explain_prediction(symbol, pred_date, model)
                save_explanation(result)
                print(f"Saved explanation: {model} {symbol} {pred_date}")
            except Exception as e:
                print(f"Failed {model} {symbol} {pred_date}: {e}")