"""Source adapters for fundamental data - PDF, XBRL, API."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional
import re

from .schema import (
    NormalizedObservation, PeriodType, ConsolidationType,
    AuditedStatus, QualityFlag
)
from .registry import get_profile
from .normalize import (
    parse_unit, convert_to_canonical, infer_period_type,
    parse_fiscal_year, standardize_metric_name
)


@dataclass
class ParsedStatement:
    """Result of parsing a financial statement document."""
    symbol: str
    fiscal_year: int
    period_type: PeriodType
    consolidation: ConsolidationType
    audited_status: AuditedStatus
    filed_at: Optional[date]
    source_name: str
    source_url: str
    observations: list[NormalizedObservation]
    raw_text: str = ""
    warnings: list[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class BaseProvider(ABC):
    """Abstract base class for data providers."""

    @abstractmethod
    def fetch(self, symbol: str, fiscal_year: int, period_type: PeriodType,
              consolidation: ConsolidationType) -> Optional[ParsedStatement]:
        """Fetch and parse a financial statement."""
        pass

    @abstractmethod
    def list_available(self, symbol: str) -> list[dict]:
        """List available statements for a symbol."""
        pass


class PDFProvider(BaseProvider):
    """Parse annual report PDFs using pdfplumber/pymupdf."""

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)

    def fetch(self, symbol: str, fiscal_year: int, period_type: PeriodType,
              consolidation: ConsolidationType) -> Optional[ParsedStatement]:
        profile = get_profile(symbol)
        safe_symbol = symbol.replace(".", "_")

        # Look for PDF in raw directory
        pattern = f"*_{consolidation.value}*.pdf"
        search_dirs = [
            self.raw_dir / safe_symbol / f"FY{fiscal_year}" / period_type.value,
            self.raw_dir / safe_symbol / f"FY{fiscal_year}",
        ]

        pdf_path = None
        for d in search_dirs:
            if d.exists():
                matches = list(d.glob(pattern))
                if matches:
                    pdf_path = matches[0]
                    break

        if not pdf_path:
            return None

        # Extract text (placeholder - real implementation needs pdfplumber/fitz)
        text = self._extract_text(pdf_path)

        # Parse tables (placeholder)
        observations = self._parse_tables(text, symbol, fiscal_year,
                                          period_type, consolidation, pdf_path)

        return ParsedStatement(
            symbol=symbol,
            fiscal_year=fiscal_year,
            period_type=period_type,
            consolidation=consolidation,
            audited_status=AuditedStatus.AUDITED,
            filed_at=None,  # Would need to extract from document
            source_name=f"Annual Report FY{fiscal_year}",
            source_url=f"file://{pdf_path}",
            observations=observations,
            raw_text=text[:5000],  # Truncated for storage
            warnings=["PDF parsing not fully implemented - manual entry recommended"],
        )

    def _extract_text(self, pdf_path: Path) -> str:
        """Extract text from PDF."""
        try:
            import fitz
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text()
            return text
        except ImportError:
            return f"[PDF text extraction requires pymupdf: {pdf_path}]"

    def _parse_tables(self, text: str, symbol: str, fiscal_year: int,
                      period_type: PeriodType, consolidation: ConsolidationType,
                      source_path: Path) -> list[NormalizedObservation]:
        """Parse financial tables from text. Placeholder for real implementation."""
        # Real implementation would use table extraction (pdfplumber, tabula-py, etc.)
        # For now, return empty - manual entry via CSV/Excel recommended
        return []

    def list_available(self, symbol: str) -> list[dict]:
        safe_symbol = symbol.replace(".", "_")
        base = self.raw_dir / safe_symbol
        if not base.exists():
            return []

        available = []
        for fy_dir in base.glob("FY*"):
            fy = int(fy_dir.name.replace("FY", ""))
            for pt_dir in fy_dir.iterdir():
                if pt_dir.is_dir():
                    for consol_dir in pt_dir.iterdir():
                        if consol_dir.is_dir():
                            pdfs = list(consol_dir.glob("*.pdf"))
                            if pdfs:
                                available.append({
                                    "fiscal_year": fy,
                                    "period_type": pt_dir.name,
                                    "consolidation": consol_dir.name,
                                    "files": [p.name for p in pdfs],
                                })
        return available


class XBRLProvider(BaseProvider):
    """Parse NSE/BSE XBRL filings."""

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)

    def fetch(self, symbol: str, fiscal_year: int, period_type: PeriodType,
              consolidation: ConsolidationType) -> Optional[ParsedStatement]:
        # XBRL parsing is complex - requires taxonomy mapping
        # Placeholder for now
        return None

    def list_available(self, symbol: str) -> list[dict]:
        return []


class ManualEntryProvider(BaseProvider):
    """Load manually entered data from CSV/Excel templates."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)

    def fetch(self, symbol: str, fiscal_year: int, period_type: PeriodType,
              consolidation: ConsolidationType) -> Optional[ParsedStatement]:
        profile = get_profile(symbol)
        safe_symbol = symbol.replace(".", "_")

        filename = f"{safe_symbol}_FY{fiscal_year}_{period_type.value}_{consolidation.value}.csv"
        path = self.data_dir / filename

        if not path.exists():
            return None

        df = pd.read_csv(path)
        observations = []

        for _, row in df.iterrows():
            metric = row.get("metric")
            if not metric:
                continue

            std_metric = standardize_metric_name(metric, is_bank(symbol))
            if not std_metric:
                continue

            value = float(row.get("value", 0))
            unit = row.get("unit", profile.unit)
            canonical_value, canonical_unit = normalize_value(value, unit, profile.unit)

            # Parse dates
            period_end = pd.to_datetime(row.get("period_end")).date()
            period_start = pd.to_datetime(row.get("period_start")).date() if row.get("period_start") else None
            filed_at = pd.to_datetime(row.get("filed_at")).date() if row.get("filed_at") else None

            pt = infer_period_type(period_end, period_start)

            obs = NormalizedObservation(
                symbol=symbol,
                metric=std_metric,
                value=canonical_value,
                unit=canonical_unit,
                currency=profile.currency,
                period_start=period_start or period_end,
                period_end=period_end,
                period_type=pt,
                fiscal_year=fiscal_year,
                consolidation=ConsolidationType(consolidation),
                audited_status=AuditedStatus(row.get("audited_status", "audited")),
                filed_at=filed_at,
                source_name=row.get("source_name", f"Manual Entry FY{fiscal_year}"),
                source_url=row.get("source_url", f"file://{path}"),
                doc_ref=row.get("doc_ref"),
                quality_flag=QualityFlag(row.get("quality_flag", "parsed_needs_review")),
                notes=row.get("notes", ""),
            )
            observations.append(obs)

        return ParsedStatement(
            symbol=symbol,
            fiscal_year=fiscal_year,
            period_type=period_type,
            consolidation=consolidation,
            audited_status=AuditedStatus.AUDITED,
            filed_at=filed_at,
            source_name=f"Manual Entry FY{fiscal_year}",
            source_url=f"file://{path}",
            observations=observations,
        )

    def list_available(self, symbol: str) -> list[dict]:
        safe_symbol = symbol.replace(".", "_")
        available = []
        for f in self.data_dir.glob(f"{safe_symbol}_FY*.csv"):
            parts = f.stem.split("_")
            if len(parts) >= 4:
                available.append({
                    "fiscal_year": int(parts[1].replace("FY", "")),
                    "period_type": parts[2],
                    "consolidation": parts[3],
                    "file": f.name,
                })
        return available


class CSVTemplateProvider:
    """Generate CSV templates for manual data entry."""

    TEMPLATE_COLUMNS = [
        "metric", "value", "unit", "period_start", "period_end",
        "filed_at", "audited_status", "source_name", "source_url",
        "doc_ref", "quality_flag", "notes"
    ]

    @staticmethod
    def generate_template(symbol: str, fiscal_year: int, period_type: PeriodType,
                          consolidation: ConsolidationType, output_path: Path) -> Path:
        """Generate a CSV template with common metrics for a company."""
        profile = get_profile(symbol)
        is_bank_flag = is_bank(symbol)

        # Standard metrics for all
        metrics = [
            "revenue", "operating_profit", "profit_after_tax", "earnings_per_share",
            "total_assets", "total_liabilities", "shareholders_equity", "borrowings",
            "cash_and_equivalents", "operating_cash_flow", "capital_expenditure",
            "free_cash_flow",
        ]

        # Add banking metrics if bank
        if is_bank_flag:
            metrics.extend([
                "net_interest_income", "net_interest_margin", "gross_npa", "net_npa",
                "gross_npa_ratio", "net_npa_ratio", "capital_adequacy_ratio",
                "casa_ratio", "tier1_capital_ratio",
            ])

        rows = []
        for m in metrics:
            rows.append({
                "metric": m,
                "value": "",
                "unit": profile.unit,
                "period_start": "",
                "period_end": "",
                "filed_at": "",
                "audited_status": "audited",
                "source_name": f"Annual Report FY{fiscal_year}",
                "source_url": "",
                "doc_ref": "",
                "quality_flag": "parsed_needs_review",
                "notes": "",
            })

        df = pd.DataFrame(rows, columns=CSVTemplateProvider.TEMPLATE_COLUMNS)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return output_path

    @staticmethod
    def generate_all_templates(data_dir: Path, fiscal_years: list[int] = None):
        """Generate templates for all companies and years."""
        if fiscal_years is None:
            fiscal_years = [2022, 2023, 2024, 2025]

        from .registry import get_all_symbols
        for symbol in get_all_symbols():
            profile = get_profile(symbol)
            for fy in fiscal_years:
                for pt in [PeriodType.ANNUAL, PeriodType.QUARTER]:
                    for consol in [ConsolidationType.CONSOLIDATED, ConsolidationType.STANDALONE]:
                        if consol == ConsolidationType.STANDALONE and is_bank(symbol):
                            continue  # Skip standalone for banks
                        filename = f"{symbol.replace('.', '_')}_FY{fy}_{pt.value}_{consol.value}.csv"
                        CSVTemplateProvider.generate_template(
                            symbol, fy, pt, consol, data_dir / filename
                        )


# Import pandas for ManualEntryProvider
import pandas as pd
from .normalize import normalize_value