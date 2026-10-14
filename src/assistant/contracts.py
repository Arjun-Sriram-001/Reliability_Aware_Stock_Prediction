"""Shared data contracts for the assistant module."""
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional, List, Any
import json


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
    credibility_tier: int = 4

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "url": self.url,
            "fiscal_period": self.fiscal_period,
            "filed_date": self.filed_date.isoformat() if self.filed_date else None,
            "doc_ref": self.doc_ref,
            "credibility_tier": self.credibility_tier,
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