"""Project glossary - definitions for Q&A assistant."""
from typing import Any, Dict, Optional

GLOSSARY: Dict[str, Dict[str, Any]] = {
    "reliability score": {
        "short": "Meta-model probability that a prediction is correct",
        "long": "A calibrated probability (0-1) from a logistic regression meta-model trained on validation data. Features: model confidence, cross-model uncertainty, 20-day volatility, recent 20-day accuracy. Higher score = meta-model expects higher accuracy.",
        "formula": "LogisticRegression(confidence, uncertainty, vol_20, recent_acc) -> P(correct)",
        "caveats": [
            "Trained on validation set only (2022-2023); test performance reflects single threshold choice",
            "p=0.85 vs random selection — does not reliably identify better days",
            "Not a probability of profit; only probability of directional correctness",
        ],
    },
    "tau": {
        "short": "Reliability threshold for trading",
        "long": "The reliability_score cutoff above which the system suggests trading. Chosen as the 70th percentile of validation scores (top 30% of days). This is a coverage rule, not an optimized threshold.",
        "formula": "tau = quantile(validation_reliability_scores, 0.70)",
        "caveats": [
            "Chosen in-sample on validation data; test performance is post-hoc",
            "No statistical evidence this threshold beats random (p=0.85)",
            "Moving tau changes coverage/accuracy tradeoff but not fundamental edge",
        ],
    },
    "position size": {
        "short": "Suggested portfolio exposure (0-20% per stock)",
        "long": "Continuous position size derived from reliability_score, penalized by model uncertainty, scaled by volatility targeting, with Kelly reference. Not a recommendation — an illustrative research calculation.",
        "formula": "base = reliability_score * max_position; uncertainty_penalty = min(1, uncertainty/0.2); vol_scalar = min(1.5, target_vol/ann_vol); kelly = max(0, 2*(p_up-0.5))*kelly_fraction*max_position; final = min(base*(1-0.5*unc_penalty)*vol_scalar, max_position)",
        "caveats": [
            "Direction probability ≠ expected return forecast",
            "Kelly sizing requires explicit payoff model (not available)",
            "Volatility targeting uses 20-day realized vol (backward-looking)",
            "No portfolio-level correlation controls",
            "Transaction costs modeled at 0.1%/side; real costs higher",
        ],
    },
    "uncertainty": {
        "short": "Standard deviation across 7 model predictions",
        "long": "Cross-model disagreement measured as std(p_up) across LR, SVM, RF, MLP, LSTM, GRU, AttnGRU. Higher uncertainty = models disagree more = penalty on position size.",
        "formula": "std(p_up_LR, p_up_SVM, p_up_RF, p_up_MLP, p_up_LSTM, p_up_GRU, p_up_AttnGRU)",
        "caveats": [
            "Models are highly correlated (same features, similar architectures)",
            "Disagreement may reflect noise, not true epistemic uncertainty",
        ],
    },
    "calibrated p_up": {
        "short": "Platt-scaled predicted probability",
        "long": "Raw model probability (p_up) passed through logistic regression calibrator fitted on validation data. Maps raw scores to empirically observed frequencies.",
        "formula": "LogisticRegression(val_p_up, val_true_label) -> calibrated_p_up",
        "caveats": [
            "Calibration on validation only; test calibration may differ",
            "Does not improve discrimination (AUC unchanged)",
        ],
    },
    "confidence": {
        "short": "Distance from 0.5, scaled to [0,1]",
        "long": "confidence = |calibrated_p_up - 0.5| * 2. Measures how far the prediction is from a coin flip.",
        "formula": "|calibrated_p_up - 0.5| * 2",
        "caveats": [
            "High confidence ≠ high accuracy (models can be confidently wrong)",
        ],
    },
    "recent accuracy": {
        "short": "20-day rolling prediction accuracy",
        "long": "Fraction of correct predictions in the last 20 trading days for that stock, lagged by 1 day to avoid look-ahead.",
        "formula": "rolling_20(is_correct).shift(1)",
        "caveats": [
            "Small sample (20 days) = high variance",
            "Past accuracy ≠ future accuracy",
        ],
    },
    "vol_20": {
        "short": "20-day realized volatility",
        "long": "Standard deviation of 1-day returns over the last 20 trading days, annualized by *√252 for volatility targeting.",
        "formula": "std(ret_1, 20) * √252",
        "caveats": [
            "Backward-looking; may not reflect forward volatility",
            "Does not capture tail risk or regime changes",
        ],
    },
    "attention weights (alpha)": {
        "short": "Input attention — feature importance per day",
        "long": "Attention-GRU's input attention mechanism. At each of the 20 days, produces a weight vector over 17 features summing to 1. Shows which features the model attended to on each day.",
        "formula": "softmax(Linear([x_t, h_{t-1}])) per day",
        "caveats": [
            "Attention ≠ feature importance or causality",
            "Near-flat weights = model found no strong pattern",
            "Correlated features may share attention arbitrarily",
        ],
    },
    "attention weights (beta)": {
        "short": "Temporal attention — day importance",
        "long": "Attention-GRU's temporal attention. Produces weights over the 20 days summing to 1. Shows which past days the model weighted most for the prediction.",
        "formula": "softmax(v^T tanh(Wh_t + Wl h_T))",
        "caveats": [
            "Attention ≠ causal importance",
            "Often near-uniform = no clear temporal pattern",
        ],
    },
    "shap": {
        "short": "SHAP (SHapley Additive exPlanations) values",
        "long": "Game-theoretic feature attributions that sum to the difference between model output and expected output. Computed with TreeExplainer (RF), LinearExplainer (LR), or KernelExplainer (DL models).",
        "formula": "Shapley values from cooperative game theory",
        "caveats": [
            "Describes model associations under chosen background, not causal effects",
            "Correlated features share/redistribute attribution",
            "Background sample choice affects values",
            "DeepSHAP for GRU/Attention is approximate",
        ],
    },
    "always-up baseline": {
        "short": "Naive benchmark: predict UP every day",
        "long": "Fraction of days in test set where price actually went up. All 7 models achieve 47.8-49.8% accuracy vs this baseline of 48.6%.",
        "formula": "mean(true_label) on test set",
        "caveats": [
            "Market has slight upward drift in this period",
            "Beating this baseline requires >48.6% accuracy",
        ],
    },
    "buy and hold": {
        "short": "Passive benchmark: hold all 5 stocks equally",
        "long": "Equal-weight portfolio of the 5 NSE stocks, rebalanced daily. Used as primary benchmark for backtest comparison.",
        "caveats": [
            "No transaction costs in B&H (unrealistic advantage)",
            "Survivorship bias: only 5 large-cap survivors",
        ],
    },
    "sharpe ratio": {
        "short": "Risk-adjusted return metric",
        "long": "Annualized mean daily return / annualized daily std * √252. Higher = better risk-adjusted performance.",
        "formula": "mean(daily_ret) / std(daily_ret) * √252",
        "caveats": [
            "Assumes normal returns; sensitive to outliers",
            "Does not distinguish upside vs downside volatility",
        ],
    },
    "max drawdown": {
        "short": "Largest peak-to-trough decline",
        "long": "Maximum percentage drop from a running peak in cumulative returns. Measures worst-case loss.",
        "formula": "min((cum_ret - peak) / peak)",
        "caveats": [
            "Path-dependent; sensitive to single bad period",
        ],
    },
    "survivorship bias": {
        "short": "Only analyzing surviving companies",
        "long": "The 5 stocks (RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK) are all large-cap survivors. Delisted/failed companies excluded. Overstates historical returns.",
        "caveats": [
            "Cannot be corrected without delisted data",
            "Major limitation for any backtest",
        ],
    },
    "look-ahead bias": {
        "short": "Using future information in historical simulation",
        "long": "Avoided by: (1) fitting scalers on train only, (2) using filed_at not period_end for fundamentals, (3) walk-forward splits. Always verify point-in-time correctness.",
        "caveats": [
            "Fundamental data especially prone — filings published weeks after period end",
        ],
    },
    "kelly criterion": {
        "short": "Optimal bet sizing formula",
        "long": "f* = (bp - q)/b where b = odds, p = win prob, q = 1-p. For binary direction with 1:1 payoff, simplifies to 2p-1. Used here only as a reference, not directly for sizing.",
        "formula": "f* = 2 * p_up - 1 (for 1:1 payoff)",
        "caveats": [
            "Requires known payoff distribution (not available for stocks)",
            "Assumes independent bets (violated by correlated stocks)",
            "Full Kelly is aggressive; fractional Kelly used here (25%)",
        ],
    },
    "volatility targeting": {
        "short": "Scale position to target portfolio volatility",
        "long": "Position scaled so that portfolio's realized volatility approaches target (default 15% annual). Reduces exposure in high-vol regimes.",
        "formula": "vol_scalar = min(1.5, target_vol / (vol_20 * √252))",
        "caveats": [
            "Uses backward-looking vol_20",
            "Cap at 1.5x prevents excessive leverage in low vol",
        ],
    },
}


def get_definition(term: str) -> Optional[Dict[str, Any]]:
    """Get definition for a term (case-insensitive)."""
    term_lower = term.lower()
    for k, v in GLOSSARY.items():
        if k.lower() == term_lower or term_lower in k.lower():
            return v
    return None


def search_glossary(query: str) -> list[tuple[str, Dict]]:
    """Search glossary for terms matching query."""
    query_lower = query.lower()
    results = []
    for term, defn in GLOSSARY.items():
        if query_lower in term.lower() or query_lower in defn["short"].lower():
            results.append((term, defn))
    return results