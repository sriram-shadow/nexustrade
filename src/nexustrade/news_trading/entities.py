"""Expanded entity-to-symbol mapping, second-order links, materiality & dedup."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime

from nexustrade.news_trading.models import EventCategory, MarketType

# Expanded liquid universe: NSE/India Nifty leaders, US liquid equities,
# Commodities, FX, Rates, and Volatility benchmarks.
SYMBOL_MARKETS: dict[str, MarketType] = {
    # NSE / India benchmarks & liquid equities
    "^NSEI": MarketType.INDIA_EQUITY,
    "^INDIAVIX": MarketType.INDIA_EQUITY,
    "RELIANCE.NS": MarketType.INDIA_EQUITY,
    "TCS.NS": MarketType.INDIA_EQUITY,
    "INFY.NS": MarketType.INDIA_EQUITY,
    "HDFCBANK.NS": MarketType.INDIA_EQUITY,
    "ICICIBANK.NS": MarketType.INDIA_EQUITY,
    "SBIN.NS": MarketType.INDIA_EQUITY,
    "LT.NS": MarketType.INDIA_EQUITY,
    "WIPRO.NS": MarketType.INDIA_EQUITY,
    "AXISBANK.NS": MarketType.INDIA_EQUITY,
    "KOTAKBANK.NS": MarketType.INDIA_EQUITY,
    "BAJFINANCE.NS": MarketType.INDIA_EQUITY,
    "BHARTIARTL.NS": MarketType.INDIA_EQUITY,
    "ITC.NS": MarketType.INDIA_EQUITY,
    "HCLTECH.NS": MarketType.INDIA_EQUITY,
    "SUNPHARMA.NS": MarketType.INDIA_EQUITY,
    "MARUTI.NS": MarketType.INDIA_EQUITY,
    "TATAMOTORS.NS": MarketType.INDIA_EQUITY,
    "NTPC.NS": MarketType.INDIA_EQUITY,
    "TITAN.NS": MarketType.INDIA_EQUITY,
    # US Benchmarks & liquid equities
    "SPY": MarketType.US_EQUITY,
    "QQQ": MarketType.US_EQUITY,
    "DIA": MarketType.US_EQUITY,
    "IWM": MarketType.US_EQUITY,
    "XLF": MarketType.US_EQUITY,
    "XLK": MarketType.US_EQUITY,
    "XLE": MarketType.US_EQUITY,
    "SMH": MarketType.US_EQUITY,
    "^VIX": MarketType.US_EQUITY,
    "AAPL": MarketType.US_EQUITY,
    "MSFT": MarketType.US_EQUITY,
    "NVDA": MarketType.US_EQUITY,
    "AMZN": MarketType.US_EQUITY,
    "GOOGL": MarketType.US_EQUITY,
    "META": MarketType.US_EQUITY,
    "JPM": MarketType.US_EQUITY,
    "BAC": MarketType.US_EQUITY,
    "GS": MarketType.US_EQUITY,
    "XOM": MarketType.US_EQUITY,
    "CVX": MarketType.US_EQUITY,
    "AVGO": MarketType.US_EQUITY,
    "TSLA": MarketType.US_EQUITY,
    "UNH": MarketType.US_EQUITY,
    "LLY": MarketType.US_EQUITY,
    "COST": MarketType.US_EQUITY,
    "WMT": MarketType.US_EQUITY,
    # Precious metals, Commodities, FX & Rates
    "GC=F": MarketType.PRECIOUS_METALS,
    "SI=F": MarketType.PRECIOUS_METALS,
    "CL=F": MarketType.COMMODITIES,
    "EURUSD=X": MarketType.FOREX,
    "USDINR=X": MarketType.FOREX,
    "^TNX": MarketType.RATES,
}

BENCHMARK_FOR_MARKET: dict[MarketType, str] = {
    MarketType.INDIA_EQUITY: "^NSEI",
    MarketType.US_EQUITY: "SPY",
    MarketType.PRECIOUS_METALS: "SPY",
    MarketType.FOREX: "SPY",
    MarketType.COMMODITIES: "SPY",
    MarketType.RATES: "SPY",
}

SECTOR_FOR_SYMBOL: dict[str, str] = {
    "HDFCBANK.NS": "India Financials",
    "ICICIBANK.NS": "India Financials",
    "SBIN.NS": "India Financials",
    "AXISBANK.NS": "India Financials",
    "KOTAKBANK.NS": "India Financials",
    "BAJFINANCE.NS": "India Financials",
    "TCS.NS": "India IT",
    "INFY.NS": "India IT",
    "WIPRO.NS": "India IT",
    "HCLTECH.NS": "India IT",
    "RELIANCE.NS": "India Energy/Conglomerate",
    "LT.NS": "India Infra",
    "NTPC.NS": "India Utilities",
    "BHARTIARTL.NS": "India Telecom",
    "ITC.NS": "India Consumer",
    "TITAN.NS": "India Consumer",
    "SUNPHARMA.NS": "India Pharma",
    "MARUTI.NS": "India Auto",
    "TATAMOTORS.NS": "India Auto",
    "JPM": "US Financials",
    "BAC": "US Financials",
    "GS": "US Financials",
    "AAPL": "US Mega-Cap Tech",
    "MSFT": "US Mega-Cap Tech",
    "GOOGL": "US Mega-Cap Tech",
    "AMZN": "US Mega-Cap Tech",
    "META": "US Mega-Cap Tech",
    "NVDA": "US Semiconductors",
    "AVGO": "US Semiconductors",
    "XOM": "US Energy",
    "CVX": "US Energy",
    "UNH": "US Healthcare",
    "LLY": "US Healthcare",
    "COST": "US Retail",
    "WMT": "US Retail",
    "TSLA": "US Auto/EV",
}

SECTOR_ETF_MAP: dict[str, str] = {
    "US Financials": "XLF",
    "US Mega-Cap Tech": "XLK",
    "US Semiconductors": "SMH",
    "US Energy": "XLE",
    "India Financials": "^NSEI",
    "India IT": "^NSEI",
}

# Candidate second-order propagation map (hints for intelligence analysis, NOT trade rules).
SECOND_ORDER_LINKS: dict[EventCategory, list[str]] = {
    EventCategory.CENTRAL_BANK: ["SPY", "QQQ", "^NSEI", "GC=F", "EURUSD=X", "USDINR=X", "^TNX"],
    EventCategory.MACRO_INFLATION: ["SPY", "QQQ", "^TNX", "GC=F", "EURUSD=X", "XLF"],
    EventCategory.GEOPOLITICS: ["GC=F", "CL=F", "SPY", "^NSEI", "XOM", "USDINR=X"],
    EventCategory.COMMODITY_GOLD: ["GC=F", "SI=F", "EURUSD=X", "^TNX"],
    EventCategory.FOREX_MACRO: ["EURUSD=X", "USDINR=X", "TCS.NS", "INFY.NS", "GC=F"],
}

ENTITY_KEYWORDS: list[tuple[tuple[str, ...], list[str], MarketType]] = [
    # India / NSE (highest priority)
    (("reliance industries", "reliance", "ril ", "jio"), ["RELIANCE.NS"], MarketType.INDIA_EQUITY),
    (("tata consultancy", "tcs"), ["TCS.NS"], MarketType.INDIA_EQUITY),
    (("infosys", "infy"), ["INFY.NS"], MarketType.INDIA_EQUITY),
    (("hdfc bank", "hdfcbank"), ["HDFCBANK.NS"], MarketType.INDIA_EQUITY),
    (("icici bank", "icicibank"), ["ICICIBANK.NS"], MarketType.INDIA_EQUITY),
    (("state bank of india", "sbi ", "sbin"), ["SBIN.NS"], MarketType.INDIA_EQUITY),
    (("larsen & toubro", "larsen and toubro", "l&t"), ["LT.NS"], MarketType.INDIA_EQUITY),
    (("wipro",), ["WIPRO.NS"], MarketType.INDIA_EQUITY),
    (("axis bank",), ["AXISBANK.NS"], MarketType.INDIA_EQUITY),
    (("kotak mahindra", "kotak bank"), ["KOTAKBANK.NS"], MarketType.INDIA_EQUITY),
    (("bajaj finance", "bajfinance"), ["BAJFINANCE.NS"], MarketType.INDIA_EQUITY),
    (("bharti airtel", "airtel"), ["BHARTIARTL.NS"], MarketType.INDIA_EQUITY),
    (("itc ltd", "itc limited", " itc "), ["ITC.NS"], MarketType.INDIA_EQUITY),
    (("hcl technologies", "hcltech", "hcl tech"), ["HCLTECH.NS"], MarketType.INDIA_EQUITY),
    (("sun pharma", "sun pharmaceutical"), ["SUNPHARMA.NS"], MarketType.INDIA_EQUITY),
    (("maruti suzuki", "maruti"), ["MARUTI.NS"], MarketType.INDIA_EQUITY),
    (("tata motors", "tatamotors"), ["TATAMOTORS.NS"], MarketType.INDIA_EQUITY),
    (("ntpc",), ["NTPC.NS"], MarketType.INDIA_EQUITY),
    (("titan company", "titan "), ["TITAN.NS"], MarketType.INDIA_EQUITY),
    (
        ("rbi", "reserve bank of india", "repo rate", "mpc"),
        ["^NSEI", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "USDINR=X"],
        MarketType.INDIA_EQUITY,
    ),
    (
        ("nifty 50", "nifty50", "nifty", "sensex", "nse ", "bse ", "sebi"),
        ["^NSEI"],
        MarketType.INDIA_EQUITY,
    ),
    # US Equities
    (("apple", "aapl", "iphone"), ["AAPL"], MarketType.US_EQUITY),
    (("microsoft", "msft", "azure"), ["MSFT"], MarketType.US_EQUITY),
    (("nvidia", "nvda"), ["NVDA"], MarketType.US_EQUITY),
    (("amazon", "amzn", "aws "), ["AMZN"], MarketType.US_EQUITY),
    (("alphabet", "googl", "google"), ["GOOGL"], MarketType.US_EQUITY),
    (("meta platforms", "facebook", "meta "), ["META"], MarketType.US_EQUITY),
    (("jpmorgan", "jp morgan", "jpm"), ["JPM"], MarketType.US_EQUITY),
    (("bank of america", "bofa"), ["BAC"], MarketType.US_EQUITY),
    (("goldman sachs", "goldman"), ["GS"], MarketType.US_EQUITY),
    (("exxon", "xom"), ["XOM"], MarketType.US_EQUITY),
    (("chevron", "cvx"), ["CVX"], MarketType.US_EQUITY),
    (("broadcom", "avgo"), ["AVGO"], MarketType.US_EQUITY),
    (("tesla", "tsla"), ["TSLA"], MarketType.US_EQUITY),
    (("unitedhealth", "unh"), ["UNH"], MarketType.US_EQUITY),
    (("eli lilly", " lly "), ["LLY"], MarketType.US_EQUITY),
    (("costco",), ["COST"], MarketType.US_EQUITY),
    (("walmart", "wmt"), ["WMT"], MarketType.US_EQUITY),
    (
        ("federal reserve", "fomc", "fed rate", "powell", "rate cut", "rate hike"),
        ["SPY", "QQQ", "GC=F", "EURUSD=X", "^TNX"],
        MarketType.US_EQUITY,
    ),
    (("s&p 500", "sp500", "spy ", "wall street"), ["SPY"], MarketType.US_EQUITY),
    (("nasdaq", "qqq "), ["QQQ"], MarketType.US_EQUITY),
    # Gold, Commodities, FX & Rates
    (("gold", "xauusd", "xau/usd", "bullion", "gc=f"), ["GC=F"], MarketType.PRECIOUS_METALS),
    (("silver", "xagusd", "si=f"), ["SI=F"], MarketType.PRECIOUS_METALS),
    (
        ("crude oil", "brent", "wti ", "opec", "cl=f"),
        ["CL=F", "XOM", "CVX"],
        MarketType.COMMODITIES,
    ),
    (("eurusd", "eur/usd", "eurozone", "ecb "), ["EURUSD=X"], MarketType.FOREX),
    (("usd/inr", "usdinr", "indian rupee", "rupee"), ["USDINR=X"], MarketType.FOREX),
    (("treasury yield", "10-year", "bond yield", "^tnx"), ["^TNX"], MarketType.RATES),
]

CATEGORY_KEYWORDS: list[tuple[EventCategory, tuple[str, ...]]] = [
    (
        EventCategory.EARNINGS,
        (
            "earnings",
            "eps",
            "quarterly results",
            "q1 ",
            "q2 ",
            "q3 ",
            "q4 ",
            "profit rises",
            "net profit",
            "revenue",
            "financial results",
        ),
    ),
    (
        EventCategory.CENTRAL_BANK,
        (
            "rbi",
            "reserve bank",
            "repo rate",
            "fomc",
            "federal reserve",
            "ecb",
            "rate cut",
            "rate hike",
            "monetary policy",
            "powell",
            "mpc ",
        ),
    ),
    (
        EventCategory.MACRO_INFLATION,
        ("cpi", "inflation", "gdp", "jobs report", "payrolls", "pmi", "wpi", "pce "),
    ),
    (
        EventCategory.GEOPOLITICS,
        (
            "war",
            "tariff",
            "sanction",
            "conflict",
            "missile",
            "geopolitical",
            "election",
            "trade deal",
        ),
    ),
    (
        EventCategory.M_AND_A,
        ("acquisition", "acquires", "merger", "buyout", "stake sale", "takeover"),
    ),
    (
        EventCategory.REGULATORY,
        ("sebi", "sec ", "8-k", "antitrust", "regulation", "penalty", "fine ", "ban "),
    ),
    (EventCategory.GUIDANCE, ("guidance", "outlook", "forecast", "raises target", "cuts forecast")),
    (
        EventCategory.CORPORATE_ACTION,
        ("dividend", "buyback", "stock split", "bonus issue", "rights issue"),
    ),
    (EventCategory.COMMODITY_GOLD, ("gold", "xauusd", "bullion", "comex")),
    (EventCategory.FOREX_MACRO, ("eurusd", "eur/usd", "usd/inr", "rupee", "forex", "dollar index")),
]

_STOP_WORDS = {
    "the",
    "a",
    "an",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "at",
    "by",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "and",
    "or",
    "after",
    "before",
    "over",
    "into",
    "new",
    "says",
    "report",
    "reports",
    "live",
    "update",
    "updates",
    "breaking",
}

_SOURCE_TIER_RELIABILITY: dict[str, float] = {
    "exchange_earnings": 0.92,
    "exchange_filing": 0.95,
    "sec_filing": 0.96,
    "central_bank_official": 0.98,
    "macro_official": 0.96,
    "provider_news": 0.72,
    "rss_news": 0.55,
    "gdelt": 0.65,
    "fixture": 0.50,
}

_CATEGORY_MATERIALITY: dict[EventCategory, float] = {
    EventCategory.CENTRAL_BANK: 0.90,
    EventCategory.MACRO_INFLATION: 0.85,
    EventCategory.EARNINGS: 0.78,
    EventCategory.M_AND_A: 0.82,
    EventCategory.GUIDANCE: 0.75,
    EventCategory.GEOPOLITICS: 0.72,
    EventCategory.REGULATORY: 0.68,
    EventCategory.CORPORATE_ACTION: 0.55,
    EventCategory.COMMODITY_GOLD: 0.50,
    EventCategory.FOREX_MACRO: 0.55,
    EventCategory.SECTOR_NEWS: 0.48,
    EventCategory.GENERAL_MARKET: 0.30,
}


def market_for_symbol(symbol: str) -> MarketType:
    if symbol in SYMBOL_MARKETS:
        return SYMBOL_MARKETS[symbol]
    up = symbol.upper()
    if up.endswith(".NS") or up.endswith(".BO") or up in ("^NSEI", "^INDIAVIX"):
        return MarketType.INDIA_EQUITY
    if up in ("GC=F", "SI=F", "XAUUSD", "XAUUSD=X"):
        return MarketType.PRECIOUS_METALS
    if up in ("CL=F",):
        return MarketType.COMMODITIES
    if up in ("^TNX",):
        return MarketType.RATES
    if up.endswith("=X"):
        return MarketType.FOREX
    return MarketType.US_EQUITY


def default_source_reliability(source_tier: str) -> float:
    return _SOURCE_TIER_RELIABILITY.get(source_tier, 0.50)


def normalize_title(title: str) -> str:
    """Lowercase, strip correction prefixes, source suffix and punctuation for dedup."""
    base = re.sub(
        r"^(?:update|updated|correction|corrects|revised|breaking)\s*:\s*",
        "",
        title.strip(),
        flags=re.IGNORECASE,
    )
    base = re.sub(r"\s+-\s+[A-Za-z0-9 .&']{2,40}$", "", base)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", base.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def content_hash_for(
    title: str,
    source_name: str,
    published_at: datetime,
    primary_symbol: str | None,
) -> str:
    day_key = published_at.strftime("%Y-%m-%d")
    raw = f"{normalize_title(title)}|{source_name.lower()}|{day_key}|{primary_symbol or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def dedup_group_id_for(title: str, published_at: datetime) -> str:
    """Cluster syndicate reprints sharing key headline tokens inside a 48h bucket."""
    tokens = [t for t in normalize_title(title).split() if len(t) >= 3 and t not in _STOP_WORDS]
    core = " ".join(sorted(set(tokens))[:8])
    bucket = int(published_at.timestamp() // (48 * 3600))
    return hashlib.sha256(f"{bucket}|{core}".encode()).hexdigest()[:16]


def title_similarity(title_a: str, title_b: str) -> float:
    """Token Jaccard similarity between two normalized headlines."""
    ta = {t for t in normalize_title(title_a).split() if len(t) >= 3 and t not in _STOP_WORDS}
    tb = {t for t in normalize_title(title_b).split() if len(t) >= 3 and t not in _STOP_WORDS}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def extract_entities_and_symbols(
    text: str,
    hint_symbol: str | None = None,
) -> tuple[list[str], list[str], MarketType]:
    """Deterministically map headline/summary text to entities and tradable symbols."""
    low = f" {text.lower()} "
    entities: list[str] = []
    symbols: list[str] = []
    detected_market: MarketType | None = None

    if hint_symbol:
        symbols.append(hint_symbol)
        detected_market = market_for_symbol(hint_symbol)

    for keywords, syms, mkt in ENTITY_KEYWORDS:
        for kw in keywords:
            if kw in low:
                entities.append(kw.strip())
                for s in syms:
                    if s not in symbols:
                        symbols.append(s)
                if detected_market is None:
                    detected_market = mkt
                break

    if detected_market is None:
        detected_market = MarketType.INDIA_EQUITY
    return sorted(set(entities)), symbols, detected_market


def classify_event_category(text: str, *, is_earnings_release: bool = False) -> EventCategory:
    if is_earnings_release:
        return EventCategory.EARNINGS
    low = f" {text.lower()} "
    for cat, kws in CATEGORY_KEYWORDS:
        if any(kw in low for kw in kws):
            return cat
    return EventCategory.GENERAL_MARKET


def estimate_event_materiality(
    *,
    category: EventCategory,
    source_tier: str,
    affected_symbols: list[str],
    numeric_surprise_pct: float | None = None,
    eps_surprise_reliable: bool = True,
    is_correction: bool = False,
    timestamp_precision: str = "unknown",
) -> float:
    """Tier-0 NON-DIRECTIONAL materiality score in [0, 1].

    Determines whether an event deserves AI analysis attention.
    NEVER implies long/short direction.
    """
    base = _CATEGORY_MATERIALITY.get(category, 0.30)
    src = default_source_reliability(source_tier)
    score = 0.60 * base + 0.25 * src
    if len(affected_symbols) >= 3:
        score += 0.08
    elif len(affected_symbols) >= 1:
        score += 0.03
    if numeric_surprise_pct is not None and eps_surprise_reliable:
        score += min(0.15, abs(numeric_surprise_pct) / 100.0)
    if is_correction:
        score += 0.05
    if timestamp_precision == "date_only":
        score *= 0.85
    return round(max(0.0, min(1.0, score)), 3)


def second_order_symbols_for(
    category: EventCategory,
    primary_symbol: str | None,
    existing_symbols: list[str],
) -> list[str]:
    """Return candidate second-order instruments for AI context (deduplicated)."""
    out: list[str] = list(existing_symbols)
    if primary_symbol and primary_symbol in SECTOR_FOR_SYMBOL:
        etf = SECTOR_ETF_MAP.get(SECTOR_FOR_SYMBOL[primary_symbol])
        if etf and etf not in out:
            out.append(etf)
    for sym in SECOND_ORDER_LINKS.get(category, []):
        if sym not in out:
            out.append(sym)
    return out[:10]
