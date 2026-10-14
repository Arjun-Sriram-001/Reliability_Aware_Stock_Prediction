"""Free web retrieval providers for Q&A assistant."""
import os
import re
import json
import time
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict, Any
from urllib.parse import quote_plus, urljoin
import requests
from bs4 import BeautifulSoup
import feedparser

from .cache import get_cache, WebCache


@dataclass
class WebEvidence:
    title: str
    url: str
    snippet: str
    source_name: str
    source_type: str  # "news", "filing", "rss", "search", "price"
    tier: int  # 1=official, 2=major news, 3=rss, 4=search
    published_at: Optional[datetime] = None
    retrieved_at: datetime = field(default_factory=datetime.now)
    credibility_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source_name": self.source_name,
            "source_type": self.source_type,
            "tier": self.tier,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "retrieved_at": self.retrieved_at.isoformat(),
            "credibility_note": self.credibility_note,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WebEvidence":
        d = d.copy()
        if d.get("published_at"):
            d["published_at"] = datetime.fromisoformat(d["published_at"])
        if d.get("retrieved_at"):
            d["retrieved_at"] = datetime.fromisoformat(d["retrieved_at"])
        return cls(**d)


class BaseProvider(ABC):
    """Abstract base class for web retrieval providers."""

    def __init__(self, cache: WebCache = None, timeout: int = 10):
        self.cache = cache or get_cache()
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass

    @property
    @abstractmethod
    def default_tier(self) -> int:
        pass

    @property
    @abstractmethod
    def default_ttl_hours(self) -> float:
        pass

    @abstractmethod
    def _search_impl(self, query: str, symbol: str, max_results: int) -> List[WebEvidence]:
        pass

    def search(self, query: str, symbol: str = "", max_results: int = 10) -> List[WebEvidence]:
        # Check cache first
        cached = self.cache.get(self.provider_name, query, symbol)
        if cached:
            return [WebEvidence.from_dict(e) for e in cached]

        try:
            results = self._search_impl(query, symbol, max_results)
            # Cache results
            if results:
                self.cache.set(
                    self.provider_name, query, symbol,
                    [r.to_dict() for r in results],
                    self.default_ttl_hours,
                    self.default_tier
                )
            return results
        except Exception as e:
            # Return stale cache if available
            cached = self.cache.get(self.provider_name, query, symbol)
            if cached:
                return [WebEvidence.from_dict(e) for e in cached]
            # Return empty on failure
            return []


class NewsAPIProvider(BaseProvider):
    """NewsAPI.org provider (free tier: 100 requests/day)."""

    @property
    def provider_name(self) -> str:
        return "newsapi"

    @property
    def default_tier(self) -> int:
        return 2

    @property
    def default_ttl_hours(self) -> float:
        return 1.0

    def _search_impl(self, query: str, symbol: str, max_results: int) -> List[WebEvidence]:
        api_key = os.getenv("NEWSAPI_KEY")
        if not api_key:
            return []

        url = "https://newsapi.org/v2/everything"
        params = {
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": min(max_results, 20),
            "apiKey": api_key,
        }

        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()

        results = []
        for article in data.get("articles", []):
            if not article.get("title") or not article.get("url"):
                continue
            results.append(WebEvidence(
                title=article["title"],
                url=article["url"],
                snippet=article.get("description") or article.get("content") or "",
                source_name=article.get("source", {}).get("name", "NewsAPI"),
                source_type="news",
                tier=2,
                published_at=datetime.fromisoformat(article["publishedAt"].replace("Z", "+00:00")) if article.get("publishedAt") else None,
                credibility_note="Major news outlet via NewsAPI",
            ))
        return results


class RSSProvider(BaseProvider):
    """RSS feed provider for financial news."""

    FEEDS = {
        "economic_times": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
        "business_standard": "https://www.business-standard.com/rss/markets-106.rss",
        "moneycontrol": "https://www.moneycontrol.com/rss/latestnews.xml",
        "mint": "https://www.livemint.com/rss/markets",
        "financial_express": "https://www.financialexpress.com/market/rss",
    }

    @property
    def provider_name(self) -> str:
        return "rss"

    @property
    def default_tier(self) -> int:
        return 3

    @property
    def default_ttl_hours(self) -> float:
        return 2.0

    def _search_impl(self, query: str, symbol: str, max_results: int) -> List[WebEvidence]:
        query_terms = query.lower().split()
        all_entries = []

        for feed_name, feed_url in self.FEEDS.items():
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:50]:
                    title = entry.get("title", "")
                    summary = entry.get("summary", "") or entry.get("description", "")
                    text = f"{title} {summary}".lower()

                    # Filter by query terms and symbol
                    if symbol:
                        sym_check = symbol.replace(".NS", "").lower()
                        if sym_check not in text and symbol.lower() not in text:
                            continue

                    # Score by query term matches
                    score = sum(1 for term in query_terms if term in text)
                    if score == 0 and query_terms:
                        continue

                    all_entries.append({
                        "title": title,
                        "url": entry.get("link", ""),
                        "snippet": summary[:500],
                        "source_name": feed_name.replace("_", " ").title(),
                        "published_at": datetime(*entry.published_parsed[:6]) if entry.get("published_parsed") else None,
                        "score": score,
                    })
            except Exception:
                continue

        # Sort by score then date
        all_entries.sort(key=lambda x: (x["score"], x["published_at"] or datetime.min), reverse=True)

        results = []
        for entry in all_entries[:max_results]:
            results.append(WebEvidence(
                title=entry["title"],
                url=entry["url"],
                snippet=entry["snippet"],
                source_name=entry["source_name"],
                source_type="rss",
                tier=3,
                published_at=entry["published_at"],
                credibility_note=f"RSS feed: {entry['source_name']}",
            ))
        return results


class DuckDuckGoProvider(BaseProvider):
    """DuckDuckGo HTML scraping (lite + regular)."""

    @property
    def provider_name(self) -> str:
        return "duckduckgo"

    @property
    def default_tier(self) -> int:
        return 4

    @property
    def default_ttl_hours(self) -> float:
        return 4.0

    def _search_impl(self, query: str, symbol: str, max_results: int) -> List[WebEvidence]:
        # Try lite.duckduckgo.com first (simpler HTML)
        url = "https://lite.duckduckgo.com/lite/"
        params = {"q": query}

        try:
            resp = self.session.post(url, data=params, timeout=self.timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            results = []
            table = soup.find("table")
            if table:
                for row in table.find_all("tr")[1:]:  # Skip header
                    cols = row.find_all("td")
                    if len(cols) >= 3:
                        link = cols[1].find("a")
                        if link and link.get("href"):
                            title = link.get_text(strip=True)
                            url = link["href"]
                            snippet = cols[2].get_text(strip=True)

                            # Filter for relevance
                            text = f"{title} {snippet}".lower()
                            if symbol:
                                sym_check = symbol.replace(".NS", "").lower()
                                if sym_check not in text and symbol.lower() not in text:
                                    continue

                            results.append(WebEvidence(
                                title=title,
                                url=url,
                                snippet=snippet,
                                source_name="DuckDuckGo",
                                source_type="search",
                                tier=4,
                                credibility_note="DuckDuckGo lite search result",
                            ))

                            if len(results) >= max_results:
                                break
            return results
        except Exception:
            return []


class YFinanceProvider(BaseProvider):
    """Yahoo Finance via yfinance library (already in stack)."""

    @property
    def provider_name(self) -> str:
        return "yfinance"

    @property
    def default_tier(self) -> int:
        return 2  # Reliable for price data

    @property
    def default_ttl_hours(self) -> float:
        return 0.083  # 5 minutes

    def _search_impl(self, query: str, symbol: str, max_results: int) -> List[WebEvidence]:
        import yfinance as yf

        if not symbol:
            return []

        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            hist = ticker.history(period="1d", interval="1m")

            results = []

            # Current price info
            if info.get("currentPrice") or info.get("regularMarketPrice"):
                price = info.get("currentPrice") or info.get("regularMarketPrice")
                change = info.get("regularMarketChange", 0)
                change_pct = info.get("regularMarketChangePercent", 0)

                results.append(WebEvidence(
                    title=f"{info.get('shortName', symbol)}: ₹{price:.2f} ({change:+.2f}, {change_pct:+.2%})",
                    url=f"https://finance.yahoo.com/quote/{symbol}",
                    snippet=f"Market cap: {info.get('marketCap', 'N/A'):,}, P/E: {info.get('trailingPE', 'N/A')}, Volume: {info.get('volume', 'N/A'):,}",
                    source_name="Yahoo Finance",
                    source_type="price",
                    tier=2,
                    credibility_note="Real-time quote via yfinance",
                ))

            # Key stats
            if info.get("fiftyTwoWeekHigh") and info.get("fiftyTwoWeekLow"):
                results.append(WebEvidence(
                    title=f"{symbol} 52-Week Range",
                    url=f"https://finance.yahoo.com/quote/{symbol}/key-statistics",
                    snippet=f"High: ₹{info['fiftyTwoWeekHigh']:.2f}, Low: ₹{info['fiftyTwoWeekLow']:.2f}",
                    source_name="Yahoo Finance",
                    source_type="price",
                    tier=2,
                    credibility_note="Key statistics via yfinance",
                ))

            return results
        except Exception:
            return []


class NSEFilingsProvider(BaseProvider):
    """NSE India corporate announcements/filings."""

    @property
    def provider_name(self) -> str:
        return "nse_filings"

    @property
    def default_tier(self) -> int:
        return 1  # Official source

    @property
    def default_ttl_hours(self) -> float:
        return 24.0

    def _search_impl(self, query: str, symbol: str, max_results: int) -> List[WebEvidence]:
        if not symbol:
            return []

        # NSE corporate announcements API
        nse_symbol = symbol.replace(".NS", "")
        url = "https://www.nseindia.com/api/corporate-announcements"
        params = {
            "index": "equities",
            "symbol": nse_symbol,
            "from_date": (datetime.now().replace(day=1) - timedelta(days=1)).strftime("%d-%m-%Y"),
            "to_date": datetime.now().strftime("%d-%m-%Y"),
        }

        try:
            # NSE requires referrer header
            self.session.headers.update({"Referer": "https://www.nseindia.com/"})
            resp = self.session.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()

            results = []
            for item in data.get("data", [])[:max_results]:
                subject = item.get("subject", "")
                # Filter by query terms
                if query:
                    query_terms = query.lower().split()
                    if not any(term in subject.lower() for term in query_terms):
                        continue

                pdf_url = item.get("attachmentUrl", "")
                if pdf_url and not pdf_url.startswith("http"):
                    pdf_url = urljoin("https://www.nseindia.com", pdf_url)

                results.append(WebEvidence(
                    title=f"NSE Filing: {subject}",
                    url=pdf_url or f"https://www.nseindia.com/companies-listing/corporate-filings-announcements",
                    snippet=item.get("description", "")[:500],
                    source_name="NSE India",
                    source_type="filing",
                    tier=1,
                    published_at=datetime.strptime(item.get("dissemDT", ""), "%d-%b-%Y %H:%M:%S") if item.get("dissemDT") else None,
                    credibility_note="Official NSE corporate announcement",
                ))
            return results
        except Exception:
            return []


class BraveSearchProvider(BaseProvider):
    """Brave Search API provider (free tier: 2000 requests/month).
    
    Get API key from: https://brave.com/search/api/
    Free tier: 2000 requests/month, no credit card required.
    """

    def __init__(self, cache: WebCache = None, timeout: int = 10):
        super().__init__(cache, timeout)
        self.api_key = os.getenv("BRAVE_API_KEY")
        self.base_url = "https://api.search.brave.com/res/v1/web/search"

    @property
    def provider_name(self) -> str:
        return "brave_search"

    @property
    def default_tier(self) -> int:
        return 3  # Search engine results

    @property
    def default_ttl_hours(self) -> float:
        return 4.0

    def _search_impl(self, query: str, symbol: str, max_results: int) -> List[WebEvidence]:
        if not self.api_key:
            return []

        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
        }
        params = {
            "q": query,
            "count": min(max_results, 20),
            "search_lang": "en",
            "country": "in",  # Focus on India for financial queries
            "safesearch": "moderate",
            "text_decorations": False,
        }

        try:
            resp = self.session.get(self.base_url, headers=headers, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()

            results = []
            for item in data.get("web", {}).get("results", []):
                if not item.get("title") or not item.get("url"):
                    continue
                
                # Calculate credibility based on domain
                domain = self._extract_domain(item["url"])
                tier = self._get_domain_tier(domain)
                
                results.append(WebEvidence(
                    title=item["title"],
                    url=item["url"],
                    snippet=item.get("description", "")[:500],
                    source_name=f"Brave Search ({domain})",
                    source_type="search",
                    tier=tier,
                    published_at=None,
                    credibility_note=f"Brave Search result from {domain}",
                ))
            return results
        except Exception as e:
            return []

    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            from urllib.parse import urlparse
            return urlparse(url).netloc.replace("www.", "")
        except Exception:
            return "unknown"

    def _get_domain_tier(self, domain: str) -> int:
        """Assign credibility tier based on domain."""
        # Tier 1: Official/authoritative
        official_domains = {
            "nseindia.com", "bseindia.com", "sebi.gov.in", "rbi.org.in",
            "mca.gov.in", "incometaxindia.gov.in", "dipp.gov.in",
            "reuters.com", "bloomberg.com", "ft.com", "wsj.com",
            "economist.com", "financialexpress.com", "business-standard.com",
            "livemint.com", "moneycontrol.com", "economictimes.indiatimes.com",
            "thehindubusinessline.com", "businessworld.in", "fortuneindia.com",
        }
        # Tier 2: Major news/financial sites
        major_domains = {
            "yahoo.com", "finance.yahoo.com", "investing.com", "tradingview.com",
            "marketwatch.com", "cnbc.com", "marketwatch.com", "thestreet.com",
            "seekingalpha.com", "morningstar.com", "zacks.com", "tipranks.com",
            "screener.in", "tickertape.in", "smallcase.com", "groww.in",
            "zerodha.com", "upstox.com", "angelone.in", "icicidirect.com",
            "hdfcsec.com", "kotaksecurities.com", "sharekhan.com", "motilaloswal.com",
        }
        # Tier 3: Wikipedia, educational, gov
        trusted_domains = {
            "wikipedia.org", "wikidata.org", "investopedia.com", "corporatefinanceinstitute.com",
            "khanacademy.org", "mit.edu", "stanford.edu", "harvard.edu",
            "gov.in", "nic.in", "india.gov.in", "pib.gov.in",
        }

        if domain in official_domains:
            return 1
        if domain in major_domains:
            return 2
        if domain in trusted_domains:
            return 3
        return 4  # Default: general web


from datetime import timedelta


# Provider registry
PROVIDERS = {
    "newsapi": NewsAPIProvider,
    "rss": RSSProvider,
    "duckduckgo": DuckDuckGoProvider,
    "yfinance": YFinanceProvider,
    "nse_filings": NSEFilingsProvider,
    "brave_search": BraveSearchProvider,
}


def get_provider(name: str, cache: WebCache = None) -> BaseProvider:
    """Get provider instance by name."""
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider: {name}")
    return PROVIDERS[name](cache)


def retrieve_web_evidence(
    queries: List[str],
    symbol: str = "",
    providers: List[str] = None,
    max_results_per_provider: int = 5,
    cache: WebCache = None,
) -> List[WebEvidence]:
    """
    Retrieve evidence from multiple providers for a list of queries.
    Returns deduplicated, sorted results.
    """
    if providers is None:
        providers = ["newsapi", "rss", "yfinance", "nse_filings", "duckduckgo"]

    all_evidence = []
    seen_urls = set()

    for provider_name in providers:
        try:
            provider = get_provider(provider_name, cache)
            for query in queries:
                results = provider.search(query, symbol, max_results_per_provider)
                for r in results:
                    if r.url not in seen_urls:
                        seen_urls.add(r.url)
                        all_evidence.append(r)
        except Exception:
            continue

    # Sort by tier, then recency
    all_evidence.sort(key=lambda e: (e.tier, e.published_at or datetime.min, e.retrieved_at), reverse=False)
    return all_evidence