"""Explainability package - model attribution and diagnostics."""
from .explain import (
    explain_prediction,
    explain_tree_model,
    explain_linear_model,
    explain_dl_model,
    save_explanation,
    load_explanation,
    precompute_explanations,
    ExplanationResult,
    FeatureAttribution,
)

__all__ = [
    "explain_prediction",
    "explain_tree_model",
    "explain_linear_model",
    "explain_dl_model",
    "save_explanation",
    "load_explanation",
    "precompute_explanations",
    "ExplanationResult",
    "FeatureAttribution",
]