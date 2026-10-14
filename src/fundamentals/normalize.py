"""Normalization utilities: units conversion, period checks, consolidation handling."""
import re
from datetime import date
from typing import Optional
import pandas as pd

from .schema import (
    NormalizedObservation, PeriodType, ConsolidationType,
    AuditedStatus, QualityFlag
)
from .registry import get_profile, is_bank


UNIT_MULTIPLIERS = {
    "rupee": 1,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakh_inr": 100_000,
    "crore": 10_000_000,
    "crore_inr": 10_000_000,
    "million": 1_000_000,
    "million_inr": 1_000_000,
    "billion": 1_000_000_000,
    "billion_inr": 1_000_000_000,
}


def parse_unit(unit_str: str) -> tuple[str, float]:
    """
    Parse unit string and return (canonical_unit, multiplier_to_rupees).
    Canonical unit is 'crore' for Indian financial statements.
    """
    unit_lower = unit_str.lower().strip()

    # Handle common variations
    if "crore" in unit_lower or "cr" == unit_lower:
        return "crore", UNIT_MULTIPLIERS["crore"]
    if "lakh" in unit_lower or "lac" in unit_lower:
        return "lakh", UNIT_MULTIPLIERS["lakh"]
    if "million" in unit_lower or "mn" == unit_lower:
        return "million", UNIT_MULTIPLIERS["million"]
    if "billion" in unit_lower or "bn" == unit_lower:
        return "billion", UNIT_MULTIPLIERS["billion"]
    if "thousand" in unit_lower or "k" == unit_lower:
        return "thousand", UNIT_MULTIPLIERS["thousand"]
    if "rupee" in unit_lower or "rs" in unit_lower or "inr" == unit_lower:
        return "rupee", UNIT_MULTIPLIERS["rupee"]

    # Default to crore for Indian statements
    return "crore", UNIT_MULTIPLIERS["crore"]


def convert_to_canonical(value: float, from_unit: str, to_unit: str = "crore") -> float:
    """Convert value from one unit to another (default: crore)."""
    _, from_mult = parse_unit(from_unit)
    _, to_mult = parse_unit(to_unit)
    return value * (from_mult / to_mult)


def normalize_value(value: float, unit: str, target_unit: str = "crore") -> tuple[float, str]:
    """Normalize value to target unit (default crore). Returns (normalized_value, target_unit)."""
    return convert_to_canonical(value, unit, target_unit), target_unit


def infer_period_type(period_end: date, period_start: Optional[date] = None) -> PeriodType:
    """Infer period type from dates."""
    if period_start:
        days = (period_end - period_start).days
        if days <= 95:
            return PeriodType.QUARTER
        elif days <= 280:
            return PeriodType.YEAR_TO_DATE
    # Default to annual for year-end dates
    if period_end.month == 3 and period_end.day == 31:
        return PeriodType.ANNUAL
    return PeriodType.ANNUAL


def parse_fiscal_year(period_end: date, fy_end_month: int = 3, fy_end_day: int = 31) -> int:
    """Determine fiscal year from period end date."""
    if period_end.month > fy_end_month or (period_end.month == fy_end_month and period_end.day >= fy_end_day):
        return period_end.year
    return period_end.year - 1


def standardize_metric_name(raw_name: str, is_bank: bool = False) -> Optional[str]:
    """Map raw financial statement line item to standardized metric name."""
    name = raw_name.lower().strip()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = name.strip("_")

    # Common mappings
    mappings = {
        # Revenue
        "total_revenue": "revenue",
        "revenue_from_operations": "revenue",
        "net_sales": "revenue",
        "income_from_operations": "revenue",
        # Operating profit
        "operating_profit": "operating_profit",
        "ebit": "operating_profit",
        "profit_before_tax_and_exceptional": "operating_profit",
        # PAT
        "profit_after_tax": "profit_after_tax",
        "net_profit": "profit_after_tax",
        "profit_for_the_period": "profit_after_tax",
        # EPS
        "basic_eps": "earnings_per_share",
        "diluted_eps": "earnings_per_share",
        "earnings_per_share": "earnings_per_share",
        # Balance sheet
        "total_assets": "total_assets",
        "total_liabilities": "total_liabilities",
        "shareholders_equity": "shareholders_equity",
        "equity": "shareholders_equity",
        "total_equity": "shareholders_equity",
        "borrowings": "borrowings",
        "total_borrowings": "borrowings",
        "debt": "borrowings",
        "cash_and_cash_equivalents": "cash_and_equivalents",
        "cash_and_equivalents": "cash_and_equivalents",
        # Cash flow
        "cash_flow_from_operations": "operating_cash_flow",
        "operating_cash_flow": "operating_cash_flow",
        "capital_expenditure": "capital_expenditure",
        "capex": "capital_expenditure",
        "free_cash_flow": "free_cash_flow",
        # Banking specific
        "net_interest_income": "net_interest_income",
        "net_interest_margin": "net_interest_margin",
        "gross_npa": "gross_npa",
        "net_npa": "net_npa",
        "gross_npa_ratio": "gross_npa_ratio",
        "net_npa_ratio": "net_npa_ratio",
        "capital_adequacy_ratio": "capital_adequacy_ratio",
        "casa_ratio": "casa_ratio",
        "tier1_capital_ratio": "tier1_capital_ratio",
    }

    for pattern, std in mappings.items():
        if pattern in name:
            return std

    return None


def validate_observation(obs: NormalizedObservation) -> list[str]:
    """Validate a normalized observation. Returns list of warnings."""
    warnings = []

    # Check unit consistency
    profile = get_profile(obs.symbol)
    if obs.unit != profile.unit:
        warnings.append(f"Unit mismatch: expected {profile.unit}, got {obs.unit}")

    # Check period consistency
    if obs.period_start >= obs.period_end:
        warnings.append("period_start >= period_end")

    # Check fiscal year consistency
    expected_fy = parse_fiscal_year(obs.period_end)
    if obs.fiscal_year != expected_fy:
        warnings.append(f"Fiscal year mismatch: expected {expected_fy}, got {obs.fiscal_year}")

    # Check consolidation for banks
    if is_bank(obs.symbol) and obs.consolidation == ConsolidationType.STANDALONE:
        warnings.append("Bank standalone results may not be comparable; prefer consolidated")

    # Check quality flag
    if obs.quality_flag != QualityFlag.VERIFIED:
        warnings.append(f"Quality flag: {obs.quality_flag.value}")

    return warnings


def deduplicate_observations(observations: list[NormalizedObservation]) -> list[NormalizedObservation]:
    """Remove duplicates, preferring VERIFIED > PARSED_NEEDS_REVIEW > others, and later retrieved_at."""
    priority = {
        QualityFlag.VERIFIED: 4,
        QualityFlag.PARSED_NEEDS_REVIEW: 3,
        QualityFlag.MISSING: 2,
        QualityFlag.RESTATED: 1,
        QualityFlag.CONFLICTING: 0,
    }

    by_key = {}
    for obs in observations:
        key = (
            obs.symbol, obs.metric, obs.fiscal_year,
            obs.period_type, obs.consolidation, obs.unit
        )
        if key not in by_key:
            by_key[key] = obs
        else:
            existing = by_key[key]
            if (priority.get(obs.quality_flag, 0) > priority.get(existing.quality_flag, 0) or
                (priority.get(obs.quality_flag, 0) == priority.get(existing.quality_flag, 0) and
                 obs.retrieved_at > existing.retrieved_at)):
                by_key[key] = obs

    return list(by_key.values())