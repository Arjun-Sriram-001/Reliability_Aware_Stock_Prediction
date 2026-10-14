"""Assistant package - grounded Q&A for research companion."""
from .router import (
    route_question,
    classify_intent,
    extract_symbol,
    extract_date,
    extract_model_name,
    extract_metrics,
    extract_period,
    extract_consolidated,
    RoutedQuestion,
    IntentType,
    get_supported_question_examples,
)

from .answer import (
    answer_question,
    AnswerContract,
    Fact,
    Source,
    answer_company_facts,
    answer_prediction_explanation,
    answer_performance,
    answer_definition,
    answer_unsupported,
)

from .glossary import (
    GLOSSARY,
    get_definition,
    search_glossary,
)

# Main entry point
def answer(
    question: str,
    default_symbol: str = None,
) -> AnswerContract:
    """
    Main entry point for Q&A.
    Returns structured AnswerContract with answer_text, facts, sources, citations.
    """
    routed = route_question(question, default_symbol)
    return answer_question(routed)