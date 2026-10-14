"""Schema definitions for normalized fundamental data and metric results."""
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional, Literal
from enum import Enum


class PeriodType(str, Enum):
    QUARTER = "quarter"
    YEAR_TO_DATE = "ytd"
    ANNUAL = "annual"


class ConsolidationType(str, Enum):
    STANDALONE = "standalone"
    CONSOLIDATED = "consolidated"


class AuditedStatus(str, Enum):
    AUDITED = "audited"
    UNAUDITED = "unaudited"
    REVIEWED = "reviewed"
    UNKNOWN = "unknown"


class QualityFlag(str, Enum):
    VERIFIED = "verified"
    PARSED_NEEDS_REVIEW = "parsed_needs_review"
    MISSING = "missing"
    RESTATED = "restated"
    CONFLICTING = "conflicting"


@dataclass(frozen=True)
class NormalizedObservation:
    """A single normalized financial observation with full provenance."""
    symbol: str
    metric: str  # standardized metric name (e.g., "revenue", "pat", "total_assets")
    value: float
    unit: str  # 'crore', 'lakh', 'million', 'rupee'
    currency: str  # 'INR'
    period_start: date
    period_end: date
    period_type: PeriodType
    fiscal_year: int
    consolidation: ConsolidationType
    audited_status: AuditedStatus
    filed_at: Optional[date]  # publication/filing date (critical for point-in-time)
    source_name: str  # e.g., "NSE XBRL", "Annual Report FY2024", "BSE Filing"
    source_url: str
    doc_ref: Optional[str] = None  # document/reference ID
    retrieved_at: datetime = field(default_factory=datetime.now)
    quality_flag: QualityFlag = QualityFlag.VERIFIED
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "metric": self.metric,
            "value": self.value,
            "unit": self.unit,
            "currency": self.currency,
            "period_start": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat(),
            "period_type": self.period_type.value,
            "fiscal_year": self.fiscal_year,
            "consolidation": self.consolidation.value,
            "audited_status": self.audited_status.value,
            "filed_at": self.filed_at.isoformat() if self.filed_at else None,
            "source_name": self.source_name,
            "source_url": self.source_url,
            "doc_ref": self.doc_ref,
            "retrieved_at": self.retrieved_at.isoformat(),
            "quality_flag": self.quality_flag.value,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NormalizedObservation":
        return cls(
            symbol=d["symbol"],
            metric=d["metric"],
            value=float(d["value"]),
            unit=d["unit"],
            currency=d["currency"],
            period_start=date.fromisoformat(d["period_start"]),
            period_end=date.fromisoformat(d["period_end"]),
            period_type=PeriodType(d["period_type"]),
            fiscal_year=int(d["fiscal_year"]),
            consolidation=ConsolidationType(d["consolidation"]),
            audited_status=AuditedStatus(d["audited_status"]),
            filed_at=date.fromisoformat(d["filed_at"]) if d.get("filed_at") else None,
            source_name=d["source_name"],
            source_url=d["source_url"],
            doc_ref=d.get("doc_ref"),
            retrieved_at=datetime.fromisoformat(d["retrieved_at"]) if d.get("retrieved_at") else datetime.now(),
            quality_flag=QualityFlag(d.get("quality_flag", "verified")),
            notes=d.get("notes", ""),
        )


@dataclass(frozen=True)
class MetricResult:
    """A computed metric with formula, inputs, and warnings."""
    name: str
    value: Optional[float]
    formula: str
    inputs: list[dict]  # each: {"metric": str, "value": float, "period": str}
    unit: str
    period: str  # e.g., "FY2024", "Q3FY2024"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "formula": self.formula,
            "inputs": self.inputs,
            "unit": self.unit,
            "period": self.period,
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class CompanyProfile:
    """UI-facing company profile."""
    symbol: str
    name: str
    sector: str
    is_bank: bool
    isin: Optional[str]
    fy_end: str
    currency: str
    unit: str
    exchange: str
    last_verified: Optional[date]
    notes: str

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        if self.last_verified:
            d["last_verified"] = self.last_verified.isoformat()
        return d


STANDARD_METRICS = [
    # Income Statement
    "revenue",
    "operating_profit",
    "profit_after_tax",
    "earnings_per_share",
    # Balance Sheet
    "total_assets",
    "total_liabilities",
    "shareholders_equity",
    "borrowings",
    "cash_and_equivalents",
    # Cash Flow
    "operating_cash_flow",
    "capital_expenditure",
    "free_cash_flow",
    # Banking-specific (only for banks)
    "net_interest_income",
    "net_interest_margin",
    "gross_npa",
    "net_npa",
    "gross_npa_ratio",
    "net_npa_ratio",
    "capital_adequacy_ratio",
    "casa_ratio",
    "tier1_capital_ratio",
]

DERIVED_METRICS = [
    "revenue_growth",
    "operating_margin",
    "net_margin",
    "return_on_equity",
    "return_on_assets",
    "debt_to_equity",
    "current_ratio",
    "interest_coverage",
    "fcf_trend",
    "cagr_revenue",
    "cagr_pat",
    "cagr_fcf",
]

ALL_METRICS = STANDARD_METRICS + DERIVED_METRICS


METRIC_FORMULAS = {
    "revenue_growth": "(revenue_t / revenue_t-1) - 1",
    "operating_margin": "operating_profit / revenue",
    "net_margin": "profit_after_tax / revenue",
    "return_on_equity": "profit_after_tax / shareholders_equity",
    "return_on_assets": "profit_after_tax / total_assets",
    "debt_to_equity": "borrowings / shareholders_equity",
    "current_ratio": "current_assets / current_liabilities",
    "interest_coverage": "operating_profit / interest_expense",
    "fcf_trend": "free_cash_flow (current) vs free_cash_flow (prior periods)",
    "cagr_revenue": "(revenue_end / revenue_start) ** (1 / n_years) - 1",
    "cagr_pat": "(pat_end / pat_start) ** (1 / n_years) - 1",
    "cagr_fcf": "(fcf_end / fcf_start) ** (1 / n_years) - 1",
    "net_interest_margin": "net_interest_income / average_earning_assets",
    "gross_npa_ratio": "gross_npa / gross_advances",
    "net_npa_ratio": "net_npa / net_advances",
    "casa_ratio": "(current_account + savings_account) / total_deposits",
}