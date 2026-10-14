"""Company registry - single source of truth for symbols, metadata, and sector rules."""
from dataclasses import dataclass
from typing import Dict, Optional
from datetime import date


@dataclass(frozen=True)
class CompanyProfile:
    symbol: str
    name: str
    sector: str
    is_bank: bool
    isin: Optional[str]
    fy_end: str  # MM-DD format
    currency: str
    unit: str  # 'crore', 'lakh', 'million', 'rupee'
    exchange: str = "NSE"
    last_verified: Optional[date] = None
    notes: str = ""


COMPANY_REGISTRY: Dict[str, CompanyProfile] = {
    "RELIANCE.NS": CompanyProfile(
        symbol="RELIANCE.NS",
        name="Reliance Industries Ltd",
        sector="energy",
        is_bank=False,
        isin="INE002A01018",
        fy_end="03-31",
        currency="INR",
        unit="crore",
        last_verified=date(2025, 1, 15),
        notes="Consolidated results primary; standalone also filed",
    ),
    "TCS.NS": CompanyProfile(
        symbol="TCS.NS",
        name="Tata Consultancy Services Ltd",
        sector="it",
        is_bank=False,
        isin="INE467B01029",
        fy_end="03-31",
        currency="INR",
        unit="crore",
        last_verified=date(2025, 1, 15),
        notes="Consolidated results primary",
    ),
    "HDFCBANK.NS": CompanyProfile(
        symbol="HDFCBANK.NS",
        name="HDFC Bank Ltd",
        sector="banking",
        is_bank=True,
        isin="INE040A01034",
        fy_end="03-31",
        currency="INR",
        unit="crore",
        last_verified=date(2025, 1, 15),
        notes="Banking-specific metrics required: NIM, GNPA/NNPA, CAR, CASA",
    ),
    "ICICIBANK.NS": CompanyProfile(
        symbol="ICICIBANK.NS",
        name="ICICI Bank Ltd",
        sector="banking",
        is_bank=True,
        isin="INE090A01021",
        fy_end="03-31",
        currency="INR",
        unit="crore",
        last_verified=date(2025, 1, 15),
        notes="Banking-specific metrics required: NIM, GNPA/NNPA, CAR, CASA",
    ),
    "INFY.NS": CompanyProfile(
        symbol="INFY.NS",
        name="Infosys Ltd",
        sector="it",
        is_bank=False,
        isin="INE009A01021",
        fy_end="03-31",
        currency="INR",
        unit="crore",
        last_verified=date(2025, 1, 15),
        notes="Consolidated results primary",
    ),
}


def get_profile(symbol: str) -> CompanyProfile:
    """Get company profile by symbol. Raises KeyError if not found."""
    return COMPANY_REGISTRY[symbol]


def get_all_symbols() -> list[str]:
    return list(COMPANY_REGISTRY.keys())


def get_bank_symbols() -> list[str]:
    return [s for s, p in COMPANY_REGISTRY.items() if p.is_bank]


def get_non_bank_symbols() -> list[str]:
    return [s for s, p in COMPANY_REGISTRY.items() if not p.is_bank]


def is_bank(symbol: str) -> bool:
    return COMPANY_REGISTRY[symbol].is_bank


SECTOR_METRIC_RULES = {
    "banking": {
        "required_metrics": [
            "net_interest_margin",
            "gross_npa_ratio",
            "net_npa_ratio",
            "capital_adequacy_ratio",
            "casa_ratio",
        ],
        "excluded_generic": ["debt_to_equity", "current_ratio", "interest_coverage"],
        "note": "Bank balance sheets are structurally different; do not compare D/E or current ratio with non-banks.",
    },
    "energy": {
        "required_metrics": ["revenue_growth", "operating_margin", "net_margin", "roe", "roa", "debt_to_equity", "fcf_trend"],
    },
    "it": {
        "required_metrics": ["revenue_growth", "operating_margin", "net_margin", "roe", "roa", "fcf_trend"],
    },
}


def get_sector_rules(sector: str) -> dict:
    return SECTOR_METRIC_RULES.get(sector, SECTOR_METRIC_RULES.get("energy", {}))