"""Grounded answer composition with citations."""
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional, List, Any
import json

from .router import RoutedQuestion, IntentType
from src.fundamentals import get_company_profile, get_fundamentals, compute_company_metrics
from src.explainability.explain import explain_prediction, ExplanationResult
from src.fundamentals.schema import MetricResult


@dataclass
class Fact:
    """A structured fact with provenance."""
    name: str
    value: Any
    unit: str
    period: str
    source_name: str
    source_url: str
    fiscal_period: str
    filed_date: Optional[date] = None
    quality_flag: str = "verified"
    formula: Optional[str] = None
    inputs: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "period": self.period,
            "source_name": self.source_name,
            "source_url": self.source_url,
            "fiscal_period": self.fiscal_period,
            "filed_date": self.filed_date.isoformat() if self.filed_date else None,
            "quality_flag": self.quality_flag,
            "formula": self.formula,
            "inputs": self.inputs,
        }


@dataclass
class Source:
    """A source reference."""
    name: str
    url: str
    fiscal_period: str
    filed_date: Optional[date] = None
    doc_ref: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "url": self.url,
            "fiscal_period": self.fiscal_period,
            "filed_date": self.filed_date.isoformat() if self.filed_date else None,
            "doc_ref": self.doc_ref,
        }


@dataclass
class AnswerContract:
    """Structured answer for UI consumption."""
    answer_text: str
    facts: List[Fact] = field(default_factory=list)
    sources: List[Source] = field(default_factory=list)
    as_of: datetime = field(default_factory=datetime.now)
    warnings: List[str] = field(default_factory=list)
    intent: Optional[str] = None
    symbol: Optional[str] = None
    prediction_date: Optional[date] = None
    model_name: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "answer_text": self.answer_text,
            "facts": [f.to_dict() for f in self.facts],
            "sources": [s.to_dict() for s in self.sources],
            "as_of": self.as_of.isoformat(),
            "warnings": self.warnings,
            "intent": self.intent,
            "symbol": self.symbol,
            "prediction_date": self.prediction_date.isoformat() if self.prediction_date else None,
            "model_name": self.model_name,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def format_value(value: Any, unit: str, metric_name: str = "") -> str:
    """Format a value for display."""
    if value is None:
        return "Not available"

    if unit == "%":
        return f"{value:.2%}"
    elif unit == "x":
        return f"{value:.2f}x"
    elif unit == "flag":
        return "Improving" if value > 0.5 else "Declining"
    elif unit == "crore":
        if abs(value) >= 100:
            return f"₹{value/100:.2f} lakh crore"
        return f"₹{value:.2f} crore"
    elif unit == "lakh":
        return f"₹{value:.2f} lakh"
    elif unit == "rupee":
        return f"₹{value:,.0f}"
    else:
        return f"{value:,.2f} {unit}"


def answer_company_facts(routed: RoutedQuestion) -> AnswerContract:
    """Answer company facts/ratios questions."""
    symbol = routed.symbol
    if not symbol:
        return AnswerContract(
            answer_text="Please specify a company (e.g., RELIANCE, TCS, HDFC Bank, ICICI Bank, INFY).",
            intent=IntentType.COMPANY_FACTS,
            warnings=["No company specified"],
        )

    profile = get_company_profile(symbol)
    period = routed.period or "annual"
    consolidated = routed.consolidated

    try:
        df = get_fundamentals(symbol, period=period, consolidated=consolidated)
        if df.empty:
            return AnswerContract(
                answer_text=f"No fundamental data available for {profile.name} ({symbol}).",
                intent=IntentType.COMPANY_FACTS,
                symbol=symbol,
                warnings=[f"No data found for {period} {('consolidated' if consolidated else 'standalone')}"],
            )

        # Compute metrics
        metrics = compute_company_metrics(symbol, period=period, consolidated=consolidated)

        # Filter to requested metrics if any
        if routed.metric_names:
            filtered = {}
            for req in routed.metric_names:
                for mname, mresult in metrics.items():
                    if req.lower() in mname.lower():
                        filtered[mname] = mresult
            metrics = filtered if filtered else metrics

        # Build answer
        facts = []
        sources = []
        lines = [f"**{profile.name} ({symbol}) — {period.capitalize()} {('Consolidated' if consolidated else 'Standalone')}**"]

        for mname, mresult in metrics.items():
            if mresult.value is None:
                warning = mresult.warnings[0] if mresult.warnings else "Data not available"
                lines.append(f"- **{mresult.name}**: Not available ({warning})")
                continue

            val_str = format_value(mresult.value, mresult.unit, mresult.name)
            lines.append(f"- **{mresult.name}**: {val_str}")

            # Add fact
            fact = Fact(
                name=mresult.name,
                value=mresult.value,
                unit=mresult.unit,
                period=mresult.period,
                source_name="Computed from filed financials",
                source_url="",
                fiscal_period=mresult.period,
                formula=mresult.formula,
                inputs=mresult.inputs,
            )
            facts.append(fact)

        # Add source info from dataframe
        if not df.empty:
            latest_row = df.iloc[-1]
            sources.append(Source(
                name=latest_row.get("source_url", "Company filing"),
                url=latest_row.get("source_url", ""),
                fiscal_period=f"FY{int(latest_row.name)}" if "fiscal_year" in df.index.names else str(latest_row.name),
                filed_date=latest_row.get("filed_at"),
            ))

        answer = AnswerContract(
            answer_text="\n".join(lines),
            facts=facts,
            sources=sources,
            intent=IntentType.COMPANY_FACTS,
            symbol=symbol,
            warnings=[
                "All values from company filings; verify against source documents",
                f"Data as of {df.index[-1] if not df.empty else 'unknown'}",
            ],
        )
        return answer

    except Exception as e:
        return AnswerContract(
            answer_text=f"Error retrieving data for {symbol}: {str(e)}",
            intent=IntentType.COMPANY_FACTS,
            symbol=symbol,
            warnings=[f"Error: {str(e)}"],
        )


def answer_prediction_explanation(routed: RoutedQuestion) -> AnswerContract:
    """Answer 'why this prediction?' questions."""
    symbol = routed.symbol
    pred_date = routed.prediction_date
    model_name = routed.model_name

    if not symbol:
        return AnswerContract(
            answer_text="Please specify a company for the prediction explanation.",
            intent=IntentType.PREDICTION_EXPLANATION,
            warnings=["No company specified"],
        )

    if not pred_date:
        return AnswerContract(
            answer_text="Please specify a prediction date (e.g., 2024-01-15).",
            intent=IntentType.PREDICTION_EXPLANATION,
            symbol=symbol,
            warnings=["No prediction date specified"],
        )

    if not model_name:
        model_name = "attn_gru"  # Default to primary model

    try:
        result: ExplanationResult = explain_prediction(symbol, pred_date, model_name)

        lines = [
            f"**{model_name.upper()} Explanation for {symbol} on {pred_date}**",
            f"Model prediction (p_up): {result.base_prediction:.3f}",
            f"Explanation method: {result.method_name}",
            f"Background sample: {result.background_sample}",
            "",
            "**Top Contributing Features:**",
        ]

        facts = []
        for i, contrib in enumerate(result.top_contributors[:8], 1):
            lines.append(f"{i}. **{contrib.feature_name}** (day {contrib.day}): SHAP = {contrib.shap_value:.4f}, value = {contrib.raw_value:.4f}")
            facts.append(Fact(
                name=f"{contrib.feature_name}_day{contrib.day}",
                value=contrib.shap_value,
                unit="shap",
                period=str(pred_date),
                source_name=f"{model_name} SHAP explanation",
                source_url="",
                fiscal_period=str(pred_date),
            ))

        lines.append("")
        lines.append("**Caveats:**")
        for caveat in result.caveats:
            lines.append(f"- {caveat}")

        answer = AnswerContract(
            answer_text="\n".join(lines),
            facts=facts,
            sources=[Source(
                name=f"{model_name} model",
                url="",
                fiscal_period=str(pred_date),
            )],
            intent=IntentType.PREDICTION_EXPLANATION,
            symbol=symbol,
            prediction_date=pred_date,
            model_name=model_name,
            warnings=result.caveats,
        )
        return answer

    except Exception as e:
        return AnswerContract(
            answer_text=f"Could not generate explanation for {model_name} {symbol} on {pred_date}: {str(e)}",
            intent=IntentType.PREDICTION_EXPLANATION,
            symbol=symbol,
            prediction_date=pred_date,
            model_name=model_name,
            warnings=[f"Error: {str(e)}"],
        )


def answer_performance(routed: RoutedQuestion) -> AnswerContract:
    """Answer performance questions."""
    try:
        # Load test metrics
        from pathlib import Path
        PRED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "predictions"

        lines = ["**Model Performance on Test Period**"]
        facts = []
        sources = []

        # Load all model predictions
        models = ["LR", "SVM", "RF", "MLP", "lstm", "gru", "attn_gru"]
        for m in models:
            path = PRED_DIR / f"{m}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            test_df = df[df["split"] == "test"]
            if test_df.empty:
                continue

            acc = (test_df["pred_label"] == test_df["true_label"]).mean()
            lines.append(f"- **{m}**: Accuracy = {acc:.2%} (n={len(test_df)})")

            facts.append(Fact(
                name=f"{m}_accuracy",
                value=acc,
                unit="%",
                period="test",
                source_name=f"{m} test predictions",
                source_url=str(path),
                fiscal_period="test",
            ))

        # Add baseline
        baseline = test_df["true_label"].mean() if not test_df.empty else 0
        lines.append(f"- **Always-UP Baseline**: {baseline:.2%}")

        answer = AnswerContract(
            answer_text="\n".join(lines),
            facts=facts,
            sources=sources,
            intent=IntentType.PERFORMANCE,
            warnings=[
                "All models achieve near-chance accuracy (47.8-49.8% vs 48.6% baseline)",
                "Reliability filter p=0.85 vs random selection — not validated",
            ],
        )
        return answer

    except Exception as e:
        return AnswerContract(
            answer_text=f"Error loading performance data: {str(e)}",
            intent=IntentType.PERFORMANCE,
            warnings=[f"Error: {str(e)}"],
        )


def answer_definition(routed: RoutedQuestion) -> AnswerContract:
    """Answer definition questions from glossary."""
    from .glossary import GLOSSARY

    # Try to match a term
    q_lower = routed.raw_question.lower()
    matched_term = None
    for term in GLOSSARY:
        if term.lower() in q_lower:
            matched_term = term
            break

    if not matched_term:
        # Return list of available terms
        lines = ["**Available Definitions:**"]
        for term, definition in GLOSSARY.items():
            lines.append(f"- **{term}**: {definition['short']}")
        return AnswerContract(
            answer_text="\n".join(lines),
            intent=IntentType.DEFINITION,
        )

    definition = GLOSSARY[matched_term]
    lines = [
        f"**{matched_term}**",
        definition["long"],
        "",
        f"*Formula:* {definition.get('formula', 'N/A')}",
    ]

    if definition.get("caveats"):
        lines.append("")
        lines.append("**Caveats:**")
        for c in definition["caveats"]:
            lines.append(f"- {c}")

    return AnswerContract(
        answer_text="\n".join(lines),
        intent=IntentType.DEFINITION,
    )


def answer_unsupported(routed: RoutedQuestion) -> AnswerContract:
    """Handle unsupported questions (e.g., 'should I buy?')."""
    lines = [
        "**This question cannot be answered with a recommendation.**",
        "",
        "This tool provides research information only and does not constitute financial advice.",
        "",
        "What I can help with:",
    ]

    for ex in get_supported_question_examples():
        lines.append(f"- {ex}")

    return AnswerContract(
        answer_text="\n".join(lines),
        intent=IntentType.UNSUPPORTED,
        warnings=[
            "Past performance does not predict future results",
            "All models at chance accuracy (47.8-49.8% vs 48.6% baseline)",
            "Reliability filter not statistically validated (p=0.85)",
        ],
    )


def get_supported_question_examples() -> List[str]:
    return [
        "What were HDFC Bank's total assets in FY2025?",
        "How did TCS revenue change over the last five fiscal years?",
        "What contributed most to the GRU prediction for INFY on 2024-01-15?",
        "How did the Attention-GRU model perform on the test period vs buy-and-hold?",
        "What does this project mean by reliability score?",
        "What is the net interest margin for ICICI Bank in FY2024?",
        "Show me the operating margin for RELIANCE over the last 3 years.",
    ]


def answer_question(routed: RoutedQuestion) -> AnswerContract:
    """Main entry point - route to appropriate handler."""
    handlers = {
        IntentType.COMPANY_FACTS: answer_company_facts,
        IntentType.PREDICTION_EXPLANATION: answer_prediction_explanation,
        IntentType.PERFORMANCE: answer_performance,
        IntentType.DEFINITION: answer_definition,
        IntentType.UNSUPPORTED: answer_unsupported,
    }

    handler = handlers.get(routed.intent, answer_unsupported)
    return handler(routed)


# Need pandas import
import pandas as pd