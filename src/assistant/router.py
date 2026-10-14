"""Question routing for grounded Q&A assistant."""
from dataclasses import dataclass, field
from datetime import date
from typing import Optional, List, Literal
from enum import Enum
import re


class IntentType(str, Enum):
    COMPANY_FACTS = "company_facts"
    PREDICTION_EXPLANATION = "prediction_explanation"
    PERFORMANCE = "performance"
    DEFINITION = "definition"
    UNSUPPORTED = "unsupported"


@dataclass
class RoutedQuestion:
    intent: IntentType
    symbol: Optional[str]
    prediction_date: Optional[date]
    model_name: Optional[str]
    metric_names: List[str]
    period: Optional[str]
    consolidated: bool
    raw_question: str
    needs_web: bool = False
    web_query_hints: List[str] = field(default_factory=list)


# Keywords for intent classification
INTENT_KEYWORDS = {
    IntentType.COMPANY_FACTS: [
        "revenue", "profit", "assets", "liabilities", "equity", "cash flow",
        "earnings", "eps", "margin", "growth", "debt", "borrowing",
        "npa", "nim", "car", "casa", "capital adequacy",
        "financial", "balance sheet", "income statement", "cash flow statement",
        "fundamental", "ratio", "roe", "roa", "cagr",
    ],
    IntentType.PREDICTION_EXPLANATION: [
        "why", "explain", "contribute", "feature", "attention", "shap",
        "prediction", "predicted", "model said", "model predicted",
        "what drove", "what caused", "factor",
    ],
    IntentType.PERFORMANCE: [
        "accuracy", "auc", "sharpe", "return", "drawdown", "win rate",
        "profit factor", "backtest", "test set", "validation",
        "performance", "metric", "benchmark", "buy and hold",
        "bnh", "equal weight",
    ],
    IntentType.DEFINITION: [
        "what is", "define", "meaning", "mean", "stand for",
        "reliability score", "tau", "position size", "uncertainty",
        "calibrated", "attention", "gru", "lstm",
    ],
}


def classify_intent(question: str) -> IntentType:
    """Classify question intent using keyword matching."""
    q_lower = question.lower()
    scores = {intent: 0 for intent in IntentType}

    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in q_lower:
                scores[intent] += 1

    # Special handling for "should I buy" type questions
    if any(phrase in q_lower for phrase in ["should i buy", "should i sell", "recommend", "advice", "invest"]):
        return IntentType.UNSUPPORTED

    max_intent = max(scores, key=scores.get)
    if scores[max_intent] == 0:
        return IntentType.UNSUPPORTED

    return max_intent


def extract_symbol(question: str) -> Optional[str]:
    """Extract stock symbol from question."""
    # Look for NSE symbols
    symbols = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS"]
    q_upper = question.upper()

    for sym in symbols:
        if sym in q_upper or sym.replace(".NS", "") in q_upper:
            return sym

    # Look for common names
    name_map = {
        "RELIANCE": "RELIANCE.NS",
        "TCS": "TCS.NS",
        "HDFC BANK": "HDFCBANK.NS",
        "HDFC": "HDFCBANK.NS",
        "ICICI BANK": "ICICIBANK.NS",
        "ICICI": "ICICIBANK.NS",
        "INFOSYS": "INFY.NS",
        "INFY": "INFY.NS",
    }

    for name, sym in name_map.items():
        if name in q_upper:
            return sym

    return None


def extract_date(question: str) -> Optional[date]:
    """Extract date from question (YYYY-MM-DD or DD-MM-YYYY)."""
    # YYYY-MM-DD
    match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", question)
    if match:
        try:
            return date.fromisoformat(match.group(1))
        except ValueError:
            pass

    # DD-MM-YYYY
    match = re.search(r"\b(\d{2}-\d{2}-\d{4})\b", question)
    if match:
        try:
            parts = match.group(1).split("-")
            return date(int(parts[2]), int(parts[1]), int(parts[0]))
        except ValueError:
            pass

    # Month name formats
    months = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12,
    }
    for month_name, month_num in months.items():
        pattern = rf"\b{month_name}\s+\d{{1,2}},?\s+\d{{4}}\b"
        match = re.search(pattern, question, re.IGNORECASE)
        if match:
            try:
                parts = match.group().replace(",", "").split()
                return date(int(parts[2]), month_num, int(parts[1]))
            except (ValueError, IndexError):
                pass

    return None


def extract_model_name(question: str) -> Optional[str]:
    """Extract model name from question."""
    models = ["lr", "logistic", "svm", "svc", "rf", "random forest", "mlp", "gru", "lstm", "attn", "attention"]
    q_lower = question.lower()

    for m in models:
        if m in q_lower:
            if m in ["lr", "logistic"]:
                return "LR"
            elif m in ["svm", "svc"]:
                return "SVM"
            elif m in ["rf", "random forest"]:
                return "RF"
            elif m == "mlp":
                return "MLP"
            elif m == "gru":
                return "gru"
            elif m == "lstm":
                return "lstm"
            elif m in ["attn", "attention"]:
                return "attn_gru"

    return None


def extract_metrics(question: str) -> List[str]:
    """Extract metric names from question."""
    metrics = [
        "revenue", "profit", "pat", "assets", "liabilities", "equity",
        "cash flow", "operating cash flow", "free cash flow", "fcf",
        "earnings", "eps", "margin", "growth", "debt", "borrowing",
        "npa", "nim", "car", "casa", "capital adequacy",
        "roe", "roa", "cagr", "ratio",
    ]
    q_lower = question.lower()
    found = []
    for m in metrics:
        if m in q_lower:
            found.append(m)
    return found


def extract_period(question: str) -> Optional[str]:
    """Extract period type from question."""
    q_lower = question.lower()
    if "quarter" in q_lower or "q1" in q_lower or "q2" in q_lower or "q3" in q_lower or "q4" in q_lower:
        return "quarter"
    if "annual" in q_lower or "yearly" in q_lower or "fiscal year" in q_lower or "fy" in q_lower:
        return "annual"
    return None


def extract_consolidated(question: str) -> bool:
    """Check if question asks for consolidated or standalone."""
    q_lower = question.lower()
    if "standalone" in q_lower:
        return False
    if "consolidated" in q_lower:
        return True
    return True  # Default to consolidated


def route_question(question: str, default_symbol: Optional[str] = None) -> RoutedQuestion:
    """Route a natural language question to the appropriate handler."""
    intent = classify_intent(question)
    symbol = extract_symbol(question) or default_symbol
    prediction_date = extract_date(question)
    model_name = extract_model_name(question)
    metrics = extract_metrics(question)
    period = extract_period(question)
    consolidated = extract_consolidated(question)

    # Determine if web search is needed
    q_lower = question.lower()
    needs_web = False
    web_query_hints = []

    # Company facts with "latest"/"recent"/"current" needs web
    if intent == IntentType.COMPANY_FACTS:
        if any(w in q_lower for w in ["latest", "recent", "today", "current", "now", "live", "updated"]):
            needs_web = True
            web_query_hints.extend(metrics or ["financial results", "quarterly results"])
        elif metrics:
            # Even without "latest", specific metric queries benefit from web
            needs_web = True
            web_query_hints.extend(metrics)

    # Performance questions about recent periods
    if intent == IntentType.PERFORMANCE:
        if any(w in q_lower for w in ["recent", "latest", "this year", "2024", "2025"]):
            needs_web = True
            web_query_hints.append("stock performance")

    # Definitions not in glossary
    if intent == IntentType.DEFINITION:
        # Check if term exists in glossary
        from .glossary import GLOSSARY
        term_found = any(term.lower() in q_lower for term in GLOSSARY.keys())
        if not term_found:
            needs_web = True
            web_query_hints.append("definition")

    # UNSUPPORTED intent - always search the web for general answers
    if intent == IntentType.UNSUPPORTED:
        needs_web = True
        # Use the original question as the search query
        web_query_hints.append(question)

    # Build query hints from symbol and intent
    if symbol:
        sym_short = symbol.replace(".NS", "")
        if needs_web and not web_query_hints:
            web_query_hints.append(f"{sym_short} latest news")
        elif not needs_web and intent == IntentType.COMPANY_FACTS:
            # Still add hints for potential web enrichment
            web_query_hints.append(f"{sym_short} financial results")

    return RoutedQuestion(
        intent=intent,
        symbol=symbol,
        prediction_date=prediction_date,
        model_name=model_name,
        metric_names=metrics,
        period=period,
        consolidated=consolidated,
        raw_question=question,
        needs_web=needs_web,
        web_query_hints=web_query_hints,
    )


def get_supported_question_examples() -> List[str]:
    """Return example questions the system can handle."""
    return [
        "What were HDFC Bank's total assets in FY2025?",
        "How did TCS revenue change over the last five fiscal years?",
        "What contributed most to the GRU prediction for INFY on 2024-01-15?",
        "How did the Attention-GRU model perform on the test period vs buy-and-hold?",
        "What does this project mean by reliability score?",
        "What is the net interest margin for ICICI Bank in FY2024?",
        "Show me the operating margin for RELIANCE over the last 3 years.",
    ]