"""Fundamentals package - company financial data layer."""
from .registry import (
    COMPANY_REGISTRY,
    CompanyProfile,
    get_profile,
    get_all_symbols,
    get_bank_symbols,
    get_non_bank_symbols,
    is_bank,
    SECTOR_METRIC_RULES,
    get_sector_rules,
)

from .schema import (
    NormalizedObservation,
    MetricResult,
    CompanyProfile as SchemaCompanyProfile,
    PeriodType,
    ConsolidationType,
    AuditedStatus,
    QualityFlag,
    STANDARD_METRICS,
    DERIVED_METRICS,
    ALL_METRICS,
    METRIC_FORMULAS,
)

from .store import (
    save_observations,
    load_observations,
    get_available_periods,
    save_raw_artifact,
    get_raw_artifacts,
    get_fundamentals_dataframe,
    get_latest_fundamentals,
    get_data_version,
    bump_data_version,
    clear_cache,
)

from .normalize import (
    parse_unit,
    convert_to_canonical,
    normalize_value,
    infer_period_type,
    parse_fiscal_year,
    standardize_metric_name,
    validate_observation,
    deduplicate_observations,
)

from .metrics import (
    MetricInputs,
    compute_all_metrics,
    compute_metrics_from_dataframe,
)

from .providers import (
    BaseProvider,
    PDFProvider,
    XBRLProvider,
    ManualEntryProvider,
    CSVTemplateProvider,
    ParsedStatement,
)

# UI-facing functions
def get_company_profile(symbol: str) -> CompanyProfile:
    """Get company profile for UI display."""
    return get_profile(symbol)


def get_fundamentals(
    symbol: str,
    period: str = "annual",
    as_of_date: Optional[date] = None,
    consolidated: bool = True,
):
    """Get fundamentals DataFrame for UI."""
    from .schema import PeriodType, ConsolidationType
    from .store import get_fundamentals_dataframe

    pt = PeriodType.ANNUAL if period == "annual" else PeriodType.QUARTER
    consol = ConsolidationType.CONSOLIDATED if consolidated else ConsolidationType.STANDALONE

    return get_fundamentals_dataframe(symbol, pt, consol, as_of_date)


def compute_company_metrics(
    symbol: str,
    period: str = "annual",
    consolidated: bool = True,
) -> dict[str, MetricResult]:
    """Compute all metrics for a company."""
    from .schema import PeriodType, ConsolidationType
    from .store import get_fundamentals_dataframe
    from .metrics import compute_metrics_from_dataframe

    pt = PeriodType.ANNUAL if period == "annual" else PeriodType.QUARTER
    consol = ConsolidationType.CONSOLIDATED if consolidated else ConsolidationType.STANDALONE

    df = get_fundamentals_dataframe(symbol, pt, consol)
    return compute_metrics_from_dataframe(symbol, df, pt.value, consol.value)


# Need to import Optional and date for type hints
from datetime import date
from typing import Optional