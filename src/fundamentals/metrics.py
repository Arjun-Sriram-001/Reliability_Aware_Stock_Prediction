"""Deterministic financial metric calculations with edge-case handling."""
from dataclasses import dataclass
from datetime import date
from typing import Optional
import math
import numpy as np
import pandas as pd

from .schema import MetricResult
from .registry import get_profile, is_bank, get_sector_rules


@dataclass
class MetricInputs:
    """Container for raw metric values needed for calculations."""
    fiscal_year: Optional[int] = None
    revenue: Optional[float] = None
    operating_profit: Optional[float] = None
    profit_after_tax: Optional[float] = None
    earnings_per_share: Optional[float] = None
    total_assets: Optional[float] = None
    total_liabilities: Optional[float] = None
    shareholders_equity: Optional[float] = None
    borrowings: Optional[float] = None
    cash_and_equivalents: Optional[float] = None
    operating_cash_flow: Optional[float] = None
    capital_expenditure: Optional[float] = None
    free_cash_flow: Optional[float] = None
    # Banking
    net_interest_income: Optional[float] = None
    net_interest_margin: Optional[float] = None
    gross_npa: Optional[float] = None
    net_npa: Optional[float] = None
    gross_npa_ratio: Optional[float] = None
    net_npa_ratio: Optional[float] = None
    capital_adequacy_ratio: Optional[float] = None
    casa_ratio: Optional[float] = None
    tier1_capital_ratio: Optional[float] = None
    # For CAGR
    revenue_history: Optional[list[tuple[int, float]]] = None  # [(fy, value), ...]
    pat_history: Optional[list[tuple[int, float]]] = None
    fcf_history: Optional[list[tuple[int, float]]] = None


def _safe_divide(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den == 0:
        return None
    return num / den


def _safe_subtract(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return a - b


def _cagr(values: list[tuple[int, float]], start_year: int, end_year: int) -> tuple[Optional[float], list[str]]:
    """Calculate CAGR with warnings for edge cases."""
    warnings = []
    start_val = next((v for y, v in values if y == start_year), None)
    end_val = next((v for y, v in values if y == end_year), None)

    if start_val is None or end_val is None:
        warnings.append(f"Missing data for CAGR: start_year={start_year} ({start_val}), end_year={end_year} ({end_val})")
        return None, warnings

    if start_val <= 0:
        warnings.append(f"CAGR not meaningful: starting value <= 0 ({start_val})")
        return None, warnings

    if end_val < 0:
        warnings.append(f"CAGR not meaningful: ending value negative ({end_val})")
        return None, warnings

    n_years = end_year - start_year
    if n_years <= 0:
        warnings.append(f"CAGR not meaningful: n_years <= 0 ({n_years})")
        return None, warnings

    cagr = (end_val / start_val) ** (1.0 / n_years) - 1
    return cagr, warnings


def compute_all_metrics(
    symbol: str,
    current: MetricInputs,
    prior: Optional[MetricInputs] = None,
    history: Optional[dict[str, list[tuple[int, float]]]] = None,
) -> dict[str, MetricResult]:
    """
    Compute all applicable metrics for a company.
    Returns dict of metric_name -> MetricResult.
    """
    profile = get_profile(symbol)
    sector_rules = get_sector_rules(profile.sector)
    is_bank_flag = is_bank(symbol)
    results = {}
    period = f"FY{current.fiscal_year if hasattr(current, 'fiscal_year') else 'current'}"

    # Revenue growth (YoY)
    if current.revenue is not None and prior and prior.revenue is not None:
        val = _safe_divide(current.revenue, prior.revenue)
        if val is not None:
            val = val - 1
        results["revenue_growth"] = MetricResult(
            name="Revenue Growth (YoY)",
            value=val,
            formula="(revenue_t / revenue_t-1) - 1",
            inputs=[
                {"metric": "revenue", "value": current.revenue, "period": "current"},
                {"metric": "revenue", "value": prior.revenue, "period": "prior"},
            ],
            unit="%",
            period=period,
        )

    # Operating margin
    val = _safe_divide(current.operating_profit, current.revenue)
    results["operating_margin"] = MetricResult(
        name="Operating Margin",
        value=val,
        formula="operating_profit / revenue",
        inputs=[
            {"metric": "operating_profit", "value": current.operating_profit, "period": "current"},
            {"metric": "revenue", "value": current.revenue, "period": "current"},
        ],
        unit="%",
        period=period,
    )

    # Net margin
    val = _safe_divide(current.profit_after_tax, current.revenue)
    results["net_margin"] = MetricResult(
        name="Net Margin",
        value=val,
        formula="profit_after_tax / revenue",
        inputs=[
            {"metric": "profit_after_tax", "value": current.profit_after_tax, "period": "current"},
            {"metric": "revenue", "value": current.revenue, "period": "current"},
        ],
        unit="%",
        period=period,
    )

    # Return on Equity
    val = _safe_divide(current.profit_after_tax, current.shareholders_equity)
    results["return_on_equity"] = MetricResult(
        name="Return on Equity (ROE)",
        value=val,
        formula="profit_after_tax / shareholders_equity",
        inputs=[
            {"metric": "profit_after_tax", "value": current.profit_after_tax, "period": "current"},
            {"metric": "shareholders_equity", "value": current.shareholders_equity, "period": "current"},
        ],
        unit="%",
        period=period,
    )

    # Return on Assets
    val = _safe_divide(current.profit_after_tax, current.total_assets)
    results["return_on_assets"] = MetricResult(
        name="Return on Assets (ROA)",
        value=val,
        formula="profit_after_tax / total_assets",
        inputs=[
            {"metric": "profit_after_tax", "value": current.profit_after_tax, "period": "current"},
            {"metric": "total_assets", "value": current.total_assets, "period": "current"},
        ],
        unit="%",
        period=period,
    )

    # Debt to Equity (skip for banks)
    if not is_bank_flag:
        val = _safe_divide(current.borrowings, current.shareholders_equity)
        results["debt_to_equity"] = MetricResult(
            name="Debt to Equity",
            value=val,
            formula="borrowings / shareholders_equity",
            inputs=[
                {"metric": "borrowings", "value": current.borrowings, "period": "current"},
                {"metric": "shareholders_equity", "value": current.shareholders_equity, "period": "current"},
            ],
            unit="x",
            period=period,
        )
    else:
        results["debt_to_equity"] = MetricResult(
            name="Debt to Equity",
            value=None,
            formula="N/A for banks",
            inputs=[],
            unit="",
            period=period,
            warnings=["Not applicable for banks; use capital_adequacy_ratio instead"],
        )

    # Current Ratio (skip for banks)
    if not is_bank_flag:
        # Need current_assets and current_liabilities - not in standard set
        results["current_ratio"] = MetricResult(
            name="Current Ratio",
            value=None,
            formula="current_assets / current_liabilities",
            inputs=[],
            unit="x",
            period=period,
            warnings=["Requires current_assets and current_liabilities (not in standard metric set)"],
        )
    else:
        results["current_ratio"] = MetricResult(
            name="Current Ratio",
            value=None,
            formula="N/A for banks",
            inputs=[],
            unit="",
            period=period,
            warnings=["Not applicable for banks"],
        )

    # Interest Coverage (skip for banks)
    if not is_bank_flag:
        # Need interest_expense - not in standard set
        results["interest_coverage"] = MetricResult(
            name="Interest Coverage",
            value=None,
            formula="operating_profit / interest_expense",
            inputs=[],
            unit="x",
            period=period,
            warnings=["Requires interest_expense (not in standard metric set)"],
        )
    else:
        results["interest_coverage"] = MetricResult(
            name="Interest Coverage",
            value=None,
            formula="N/A for banks",
            inputs=[],
            unit="",
            period=period,
            warnings=["Not applicable for banks"],
        )

    # Free Cash Flow Trend
    if current.free_cash_flow is not None and prior and prior.free_cash_flow is not None:
        trend = "improving" if current.free_cash_flow > prior.free_cash_flow else "declining"
        results["fcf_trend"] = MetricResult(
            name="Free Cash Flow Trend",
            value=1.0 if trend == "improving" else 0.0,
            formula="free_cash_flow_t vs free_cash_flow_t-1",
            inputs=[
                {"metric": "free_cash_flow", "value": current.free_cash_flow, "period": "current"},
                {"metric": "free_cash_flow", "value": prior.free_cash_flow, "period": "prior"},
            ],
            unit="flag",
            period=period,
            warnings=[f"FCF {trend} YoY"],
        )

    # CAGR calculations (if history provided)
    if history:
        revenue_hist = history.get("revenue", [])
        pat_hist = history.get("profit_after_tax", [])
        fcf_hist = history.get("free_cash_flow", [])

        if revenue_hist:
            years = [y for y, _ in revenue_hist]
            start_y, end_y = min(years), max(years)
            if end_y - start_y >= 3:  # At least 3 years for meaningful CAGR
                cagr, warns = _cagr(revenue_hist, start_y, end_y)
                results["cagr_revenue"] = MetricResult(
                    name=f"Revenue CAGR ({start_y}-{end_y})",
                    value=cagr,
                    formula="(revenue_end / revenue_start) ** (1 / n_years) - 1",
                    inputs=[{"metric": "revenue", "value": v, "period": f"FY{y}"} for y, v in revenue_hist],
                    unit="%",
                    period=f"FY{start_y}-FY{end_y}",
                    warnings=warns,
                )

        if pat_hist:
            years = [y for y, _ in pat_hist]
            start_y, end_y = min(years), max(years)
            if end_y - start_y >= 3:
                cagr, warns = _cagr(pat_hist, start_y, end_y)
                results["cagr_pat"] = MetricResult(
                    name=f"PAT CAGR ({start_y}-{end_y})",
                    value=cagr,
                    formula="(pat_end / pat_start) ** (1 / n_years) - 1",
                    inputs=[{"metric": "profit_after_tax", "value": v, "period": f"FY{y}"} for y, v in pat_hist],
                    unit="%",
                    period=f"FY{start_y}-FY{end_y}",
                    warnings=warns,
                )

        if fcf_hist:
            years = [y for y, _ in fcf_hist]
            start_y, end_y = min(years), max(years)
            if end_y - start_y >= 3:
                cagr, warns = _cagr(fcf_hist, start_y, end_y)
                results["cagr_fcf"] = MetricResult(
                    name=f"FCF CAGR ({start_y}-{end_y})",
                    value=cagr,
                    formula="(fcf_end / fcf_start) ** (1 / n_years) - 1",
                    inputs=[{"metric": "free_cash_flow", "value": v, "period": f"FY{y}"} for y, v in fcf_hist],
                    unit="%",
                    period=f"FY{start_y}-FY{end_y}",
                    warnings=warns,
                )

    # Banking-specific metrics (pass-through if available)
    if is_bank_flag:
        for metric_name, display_name in [
            ("net_interest_margin", "Net Interest Margin (NIM)"),
            ("gross_npa_ratio", "Gross NPA Ratio"),
            ("net_npa_ratio", "Net NPA Ratio"),
            ("capital_adequacy_ratio", "Capital Adequacy Ratio (CAR)"),
            ("casa_ratio", "CASA Ratio"),
        ]:
            val = getattr(current, metric_name, None)
            results[metric_name] = MetricResult(
                name=display_name,
                value=val,
                formula=f"Direct from filing" if val is not None else "Not available in parsed data",
                inputs=[{"metric": metric_name, "value": val, "period": "current"}] if val is not None else [],
                unit="%",
                period=period,
                warnings=["Not available in parsed data"] if val is None else [],
            )

    return results


def compute_metrics_from_dataframe(
    symbol: str,
    df: pd.DataFrame,
    period_type: str = "annual",
    consolidation: str = "consolidated",
) -> dict[str, MetricResult]:
    """
    Compute metrics from a pivoted DataFrame (fiscal_year x metric).
    Expects columns from STANDARD_METRICS.
    """
    if df.empty:
        return {}

    # Sort by fiscal year
    df = df.sort_index()
    years = df.index.tolist()

    # Need at least current year
    current_year = years[-1]
    current = MetricInputs(
        fiscal_year=current_year,
        revenue=df.loc[current_year, "revenue"] if "revenue" in df.columns else None,
        operating_profit=df.loc[current_year, "operating_profit"] if "operating_profit" in df.columns else None,
        profit_after_tax=df.loc[current_year, "profit_after_tax"] if "profit_after_tax" in df.columns else None,
        earnings_per_share=df.loc[current_year, "earnings_per_share"] if "earnings_per_share" in df.columns else None,
        total_assets=df.loc[current_year, "total_assets"] if "total_assets" in df.columns else None,
        total_liabilities=df.loc[current_year, "total_liabilities"] if "total_liabilities" in df.columns else None,
        shareholders_equity=df.loc[current_year, "shareholders_equity"] if "shareholders_equity" in df.columns else None,
        borrowings=df.loc[current_year, "borrowings"] if "borrowings" in df.columns else None,
        cash_and_equivalents=df.loc[current_year, "cash_and_equivalents"] if "cash_and_equivalents" in df.columns else None,
        operating_cash_flow=df.loc[current_year, "operating_cash_flow"] if "operating_cash_flow" in df.columns else None,
        capital_expenditure=df.loc[current_year, "capital_expenditure"] if "capital_expenditure" in df.columns else None,
        free_cash_flow=df.loc[current_year, "free_cash_flow"] if "free_cash_flow" in df.columns else None,
        net_interest_income=df.loc[current_year, "net_interest_income"] if "net_interest_income" in df.columns else None,
        net_interest_margin=df.loc[current_year, "net_interest_margin"] if "net_interest_margin" in df.columns else None,
        gross_npa=df.loc[current_year, "gross_npa"] if "gross_npa" in df.columns else None,
        net_npa=df.loc[current_year, "net_npa"] if "net_npa" in df.columns else None,
        gross_npa_ratio=df.loc[current_year, "gross_npa_ratio"] if "gross_npa_ratio" in df.columns else None,
        net_npa_ratio=df.loc[current_year, "net_npa_ratio"] if "net_npa_ratio" in df.columns else None,
        capital_adequacy_ratio=df.loc[current_year, "capital_adequacy_ratio"] if "capital_adequacy_ratio" in df.columns else None,
        casa_ratio=df.loc[current_year, "casa_ratio"] if "casa_ratio" in df.columns else None,
        tier1_capital_ratio=df.loc[current_year, "tier1_capital_ratio"] if "tier1_capital_ratio" in df.columns else None,
    )

    # Prior year for YoY
    prior = None
    if len(years) >= 2:
        prior_year = years[-2]
        prior = MetricInputs(
            fiscal_year=prior_year,
            revenue=df.loc[prior_year, "revenue"] if "revenue" in df.columns else None,
            operating_profit=df.loc[prior_year, "operating_profit"] if "operating_profit" in df.columns else None,
            profit_after_tax=df.loc[prior_year, "profit_after_tax"] if "profit_after_tax" in df.columns else None,
            free_cash_flow=df.loc[prior_year, "free_cash_flow"] if "free_cash_flow" in df.columns else None,
        )

    # History for CAGR
    history = {}
    for metric in ["revenue", "profit_after_tax", "free_cash_flow"]:
        if metric in df.columns:
            vals = [(int(y), df.loc[y, metric]) for y in years if pd.notna(df.loc[y, metric])]
            if len(vals) >= 2:
                history[metric] = vals

    return compute_all_metrics(symbol, current, prior, history)