"""Synthesis module: merge local facts with web evidence into grounded answers."""
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

from .router import RoutedQuestion, IntentType
from .contracts import AnswerContract, Fact, Source
from .web_retrieval import WebEvidence, retrieve_web_evidence
from .glossary import GLOSSARY, get_definition


@dataclass
class ExtractedClaim:
    """A structured claim extracted from web evidence."""
    metric_name: str
    value: Any
    unit: str
    period: str
    source: WebEvidence
    confidence: float  # 0-1 based on tier + recency + cross-ref


def extract_claims_from_evidence(evidence: List[WebEvidence], symbol: str, intent: IntentType) -> List[ExtractedClaim]:
    """Extract structured claims from web evidence snippets."""
    claims = []

    # Patterns for financial metrics
    patterns = {
        "nim": r"(?:net interest margin|nim)[:\s]*([\d.]+)\s*%",
        "gnpa": r"(?:gross npa|gnpa)[:\s]*([\d.]+)\s*%",
        "nnpa": r"(?:net npa|nnpa)[:\s]*([\d.]+)\s*%",
        "car": r"(?:capital adequacy|car)[:\s]*([\d.]+)\s*%",
        "casa": r"(?:casa)[:\s]*([\d.]+)\s*%",
        "revenue": r"(?:revenue|sales|turnover)[:\s]*[₹$]?\s*([\d,]+\.?\d*)\s*(crore|lakh|cr|bn|billion|million)",
        "profit": r"(?:profit|pat|net profit)[:\s]*[₹$]?\s*([\d,]+\.?\d*)\s*(crore|lakh|cr|bn|billion|million)",
        "eps": r"(?:eps|earnings per share)[:\s]*[₹$]?\s*([\d.]+)",
        "price": r"(?:price|trading at|quote)[:\s]*[₹$]?\s*([\d,]+\.?\d*)",
        "change_pct": r"(?:up|down|change|gain|loss)[:\s]*([\d.]+)\s*%",
    }

    for ev in evidence:
        text = f"{ev.title} {ev.snippet}".lower()

        # Check if relevant to symbol
        if symbol:
            sym = symbol.replace(".NS", "").lower()
            if sym not in text and symbol.lower() not in text:
                continue

        for metric, pattern in patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    value_str = match.group(1).replace(",", "")
                    value = float(value_str)
                    unit = match.group(2) if match.lastindex >= 2 else "%"

                    # Determine period from context
                    period = "recent"
                    if "q1" in text or "quarter 1" in text:
                        period = "Q1"
                    elif "q2" in text or "quarter 2" in text:
                        period = "Q2"
                    elif "q3" in text or "quarter 3" in text:
                        period = "Q3"
                    elif "q4" in text or "quarter 4" in text:
                        period = "Q4"
                    elif "fy" in text or "fiscal" in text:
                        fy_match = re.search(r"fy\s*(\d{2,4})", text)
                        if fy_match:
                            period = f"FY{fy_match.group(1)}"

                    # Confidence based on tier and specificity
                    confidence = 0.5
                    if ev.tier == 1:
                        confidence += 0.3
                    elif ev.tier == 2:
                        confidence += 0.2
                    if ev.published_at and (datetime.now() - ev.published_at).days < 7:
                        confidence += 0.1

                    claims.append(ExtractedClaim(
                        metric_name=metric,
                        value=value,
                        unit=unit,
                        period=period,
                        source=ev,
                        confidence=min(confidence, 1.0),
                    ))
                except (ValueError, IndexError):
                    continue

    return claims


def cross_reference_claims(local_facts: List[Fact], web_claims: List[ExtractedClaim]) -> List[Tuple[Fact, List[ExtractedClaim]]]:
    """Cross-reference local facts with web claims."""
    matched = []
    for fact in local_facts:
        matching_claims = []
        for claim in web_claims:
            if claim.metric_name.lower() in fact.name.lower() or fact.name.lower() in claim.metric_name.lower():
                matching_claims.append(claim)
        matched.append((fact, matching_claims))
    return matched


def merge_evidence(
    local_facts: List[Fact],
    web_evidence: List[WebEvidence],
    intent: IntentType,
    symbol: str,
    routed: RoutedQuestion,
) -> AnswerContract:
    """
    Merge local facts with web evidence into a unified AnswerContract.
    """
    if not web_evidence:
        # No web evidence, return local-only answer
        return AnswerContract(
            answer_text="",  # Will be filled by caller
            facts=local_facts,
            sources=[Source(name=f.source_name, url=f.source_url, fiscal_period=f.period) for f in local_facts],
            intent=intent.value,
            symbol=symbol,
            warnings=["No live web sources available; showing last verified local data"],
        )

    # Extract claims from web evidence
    web_claims = extract_claims_from_evidence(web_evidence, symbol, intent)

    # Cross-reference with local facts
    cross_refs = cross_reference_claims(local_facts, web_claims)

    # Build merged facts
    merged_facts = []
    merged_sources = []
    warnings = []

    # Add local facts with web corroboration
    for fact, matching_claims in cross_refs:
        merged_fact = fact
        if matching_claims:
            # Use highest confidence web claim to update/verify
            best_claim = max(matching_claims, key=lambda c: c.confidence)
            if best_claim.confidence > 0.7:
                # Web corroborates - add note
                merged_fact = Fact(
                    name=fact.name,
                    value=fact.value,
                    unit=fact.unit,
                    period=fact.period,
                    source_name=fact.source_name + " + " + best_claim.source.source_name,
                    source_url=fact.source_url or best_claim.source.url,
                    fiscal_period=fact.fiscal_period,
                    filed_date=fact.filed_date,
                    formula=fact.formula,
                    inputs=fact.inputs,
                )
                merged_sources.append(Source(
                    name=best_claim.source.source_name,
                    url=best_claim.source.url,
                    fiscal_period=best_claim.period,
                    filed_date=best_claim.source.published_at,
                ))
        merged_facts.append(merged_fact)

    # Add new web-only claims (not in local data)
    local_metric_names = {f.name.lower() for f in local_facts}
    for claim in web_claims:
        if claim.metric_name not in local_metric_names and claim.confidence > 0.6:
            merged_facts.append(Fact(
                name=claim.metric_name.upper(),
                value=claim.value,
                unit=claim.unit,
                period=claim.period,
                source_name=claim.source.source_name,
                source_url=claim.source.url,
                fiscal_period=claim.period,
                filed_date=claim.source.published_at,
            ))
            merged_sources.append(Source(
                name=claim.source.source_name,
                url=claim.source.url,
                fiscal_period=claim.period,
                filed_date=claim.source.published_at,
            ))

    # Collect unique sources
    all_sources = {}
    for f in local_facts:
        if f.source_url:
            all_sources[f.source_url] = Source(name=f.source_name, url=f.source_url, fiscal_period=f.period, filed_date=f.filed_date)
    for ev in web_evidence:
        if ev.url not in all_sources:
            all_sources[ev.url] = Source(
                name=ev.source_name,
                url=ev.url,
                fiscal_period="recent",
                filed_date=ev.published_at,
            )

    # Add tier info to source
    for src in all_sources.values():
        src.credibility_tier = 1  # default
        for ev in web_evidence:
            if ev.url == src.url:
                src.credibility_tier = ev.tier
                break

    # Generate warnings
    if not web_claims:
        warnings.append("No structured claims extracted from web sources")
    if all(c.confidence < 0.6 for c in web_claims):
        warnings.append("Web sources have low confidence; verify independently")
    if not any(ev.tier <= 2 for ev in web_evidence):
        warnings.append("No Tier 1/2 (official/major news) sources found")

    return AnswerContract(
        answer_text="",  # Filled by caller
        facts=merged_facts,
        sources=list(all_sources.values()),
        intent=intent.value,
        symbol=symbol,
        warnings=warnings,
    )


def generate_answer_text(
    routed: RoutedQuestion,
    merged: AnswerContract,
    local_answer_text: str,
) -> str:
    """Generate final answer text combining local and web information."""
    # For UNSUPPORTED with web results, build answer from web evidence
    if routed.intent == IntentType.UNSUPPORTED and merged.facts:
        lines = [
            f"**Web Search Results for:** \"{routed.raw_question}\"",
            "",
        ]
        
        # Group facts by source for better organization
        from collections import defaultdict
        sources_map = defaultdict(list)
        for fact in merged.facts:
            sources_map[fact.source_name].append(fact)
        
        for source_name, facts in sources_map.items():
            lines.append(f"**📰 {source_name}**")
            for fact in facts[:3]:  # Top 3 per source
                tier_badge = {1: "🟢", 2: "🔵", 3: "🟡", 4: "⚪"}.get(
                    getattr(next((s for s in merged.sources if s.url == fact.source_url), None), "credibility_tier", 4),
                    "⚪"
                )
                val_str = format_fact_value(fact.value, fact.unit)
                lines.append(f"{tier_badge} **{fact.name}**: {val_str} ({fact.period})")
                if fact.source_url:
                    lines.append(f"   → [{fact.source_name}]({fact.source_url})")
            lines.append("")
        
        # Add warnings
        if merged.warnings:
            lines.append("**⚠️ Notes:**")
            for w in merged.warnings:
                lines.append(f"- {w}")
        
        # Add source attribution
        if merged.sources:
            lines.append("")
            lines.append("**📄 Sources:**")
            for src in merged.sources[:10]:
                tier_label = {1: "Official", 2: "Major News", 3: "RSS Feed", 4: "Search"}.get(src.credibility_tier, "Unknown")
                tier_badge = {1: "🟢", 2: "🔵", 3: "🟡", 4: "⚪"}.get(src.credibility_tier, "⚪")
                filed = f" ({src.filed_date.strftime('%Y-%m-%d')})" if src.filed_date else ""
                lines.append(f"{tier_badge} [{src.name}]({src.url}) — {tier_label}{filed}")
        
        lines.append("")
        lines.append("*Disclaimer: This information is from web search results. Verify independently before making decisions.*")
        
        return "\n".join(lines)

    lines = [local_answer_text]

    # Add web-sourced updates
    web_facts = [f for f in merged.facts if f.source_name and ("news" in f.source_name.lower() or "rss" in f.source_name.lower() or "nse" in f.source_name.lower() or "yahoo" in f.source_name.lower() or "duckduckgo" in f.source_name.lower() or "brave" in f.source_name.lower())]

    if web_facts:
        lines.append("")
        lines.append("**📰 Live Updates:**")
        for fact in web_facts[:5]:  # Limit to top 5
            tier_badge = {1: "🟢", 2: "🔵", 3: "🟡", 4: "⚪"}.get(
                getattr(next((s for s in merged.sources if s.url == fact.source_url), None), "credibility_tier", 4),
                "⚪"
            )
            val_str = format_fact_value(fact.value, fact.unit)
            lines.append(f"{tier_badge} **{fact.name}**: {val_str} ({fact.period}) [{fact.source_name}]")

    # Add warnings
    if merged.warnings:
        lines.append("")
        lines.append("**⚠️ Notes:**")
        for w in merged.warnings:
            lines.append(f"- {w}")

    # Add source attribution
    if merged.sources:
        lines.append("")
        lines.append("**📄 Sources:**")
        for src in merged.sources[:10]:
            tier_label = {1: "Official", 2: "Major News", 3: "RSS Feed", 4: "Search"}.get(src.credibility_tier, "Unknown")
            tier_badge = {1: "🟢", 2: "🔵", 3: "🟡", 4: "⚪"}.get(src.credibility_tier, "⚪")
            filed = f" ({src.filed_date.strftime('%Y-%m-%d')})" if src.filed_date else ""
            lines.append(f"{tier_badge} [{src.name}]({src.url}) — {tier_label}{filed}")

    return "\n".join(lines)


def format_fact_value(value: Any, unit: str) -> str:
    if value is None:
        return "N/A"
    if unit == "%":
        return f"{value:.2%}"
    elif unit == "x":
        return f"{value:.2f}x"
    elif unit in ("crore", "cr"):
        if abs(value) >= 100:
            return f"₹{value/100:.2f} lakh cr"
        return f"₹{value:.2f} cr"
    elif unit in ("lakh", "lac"):
        return f"₹{value:.2f} lakh"
    elif unit in ("billion", "bn"):
        return f"₹{value:.2f} bn"
    elif unit in ("million", "mn"):
        return f"₹{value:.2f} mn"
    else:
        return f"{value:,.2f} {unit}"


def answer_with_web(
    routed: RoutedQuestion,
    local_answer: AnswerContract,
) -> AnswerContract:
    """
    Main entry: enhance a local answer with web evidence.
    """
    # Determine if web search needed
    needs_web = routed.needs_web
    if not needs_web and routed.intent == IntentType.COMPANY_FACTS:
        # Check if user asked for "latest" or "recent"
        if any(w in routed.raw_question.lower() for w in ["latest", "recent", "today", "current", "now"]):
            needs_web = True

    if not needs_web:
        return local_answer

    # Build web queries from routed question
    queries = build_web_queries(routed)

    # For UNSUPPORTED intent, add the raw question as a query and use general search providers
    if routed.intent == IntentType.UNSUPPORTED:
        # Use general web search providers for unsupported questions
        providers = ["brave_search", "duckduckgo", "rss", "newsapi"]
    else:
        providers = None  # Use default providers

    # Retrieve web evidence
    web_evidence = retrieve_web_evidence(queries, routed.symbol or "", providers=providers)

    # Merge
    merged = merge_evidence(
        local_facts=local_answer.facts,
        web_evidence=web_evidence,
        intent=routed.intent,
        symbol=routed.symbol or "",
        routed=routed,
    )

    # Generate final answer text
    merged.answer_text = generate_answer_text(routed, merged, local_answer.answer_text)

    return merged


def build_web_queries(routed: RoutedQuestion) -> List[str]:
    """Build search queries from routed question."""
    queries = []
    symbol = routed.symbol or ""
    sym_short = symbol.replace(".NS", "") if symbol else ""

    # Base queries from intent
    if routed.intent == IntentType.COMPANY_FACTS:
        for metric in routed.metric_names:
            queries.append(f"{sym_short} {metric} latest")
            queries.append(f"{sym_short} {metric} 2024 2025")
        if not routed.metric_names:
            queries.append(f"{sym_short} financial results latest")
            queries.append(f"{sym_short} quarterly results")

    elif routed.intent == IntentType.PERFORMANCE:
        queries.append(f"{sym_short} stock performance 2024")
        queries.append(f"{sym_short} earnings analysis")

    # Add symbol-specific query
    if sym_short:
        queries.append(f"{sym_short} news today")
        queries.append(f"{sym_short} NSE announcement")

    # Deduplicate
    seen = set()
    unique = []
    for q in queries:
        q_lower = q.lower()
        if q_lower not in seen:
            seen.add(q_lower)
            unique.append(q)

    return unique[:8]  # Limit total queries