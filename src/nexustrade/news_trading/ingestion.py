"""Multi-source discovery bots with provenance, dedup, revisions & reliability.

Bots strictly DISCOVER, normalize, deduplicate, classify materiality, and enqueue
events for intelligent analysis. They NEVER emit directional trade decisions.
"""

from __future__ import annotations

import email.utils
import math
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import yfinance as yf

from nexustrade.news_trading.entities import (
    classify_event_category,
    content_hash_for,
    dedup_group_id_for,
    default_source_reliability,
    estimate_event_materiality,
    extract_entities_and_symbols,
    market_for_symbol,
    second_order_symbols_for,
    title_similarity,
)
from nexustrade.news_trading.models import (
    DataHealthReport,
    EPSSurpriseQuality,
    EventCategory,
    EventRevisionRecord,
    NewsEventRecord,
    PendingAnalysisItem,
    SourceReliabilityRecord,
    SourceTier,
    TimestampPrecision,
    TimestampQuality,
)
from nexustrade.news_trading.store import NewsTradingStore

_UPDATE_MARKERS = ("update:", "updated:", "corrects:", "correction:", "revised:", "restate")


def assess_eps_surprise_quality(
    eps_estimate: float | None,
    eps_reported: float | None,
    provider_surprise_pct: float | None = None,
) -> tuple[float | None, EPSSurpriseQuality, bool, str | None]:
    """Validate EPS surprise without discarding large legitimate beats/misses."""
    if eps_estimate is None:
        return provider_surprise_pct, "missing_estimate", False, "No consensus EPS estimate."
    if abs(eps_estimate) < 1e-9:
        return (
            None,
            "zero_estimate",
            False,
            "EPS estimate is zero; percentage surprise is undefined (retain raw EPS delta).",
        )
    if eps_estimate < 0.0:
        surp = provider_surprise_pct
        if surp is None and eps_reported is not None:
            surp = ((eps_reported - eps_estimate) / abs(eps_estimate)) * 100.0
        return (
            surp,
            "negative_estimate",
            False,
            "Negative EPS estimate; percentage surprise sign/magnitude can mislead.",
        )
    surp = provider_surprise_pct
    if surp is None and eps_reported is not None:
        surp = ((eps_reported - eps_estimate) / abs(eps_estimate)) * 100.0
    if abs(eps_estimate) < 0.05:
        return (
            surp,
            "near_zero_estimate",
            False,
            "Near-zero EPS estimate (|est| < 0.05); percentage surprise is unstable.",
        )
    if surp is not None and abs(surp) > 100.0:
        return (
            surp,
            "extreme_pct_flagged",
            True,
            "Extreme surprise (|%| > 100%); retained (check for one-off or split adjustment).",
        )
    return surp, "valid", True, None


_IST = ZoneInfo("Asia/Kolkata")
_NY = ZoneInfo("America/New_York")
_LA = ZoneInfo("America/Los_Angeles")


def _parse_exchange_local_to_utc(dt: datetime, local_tz: ZoneInfo) -> datetime:
    """Interpret naive exchange timestamps in ``local_tz`` and convert to UTC.

    Already timezone-aware datetimes are converted via ``astimezone(UTC)`` without
    overwriting their original offset.
    """
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=local_tz).astimezone(UTC)
    return dt.astimezone(UTC)


def classify_google_rss_timestamp(pub_dt: datetime) -> tuple[TimestampQuality, TimestampPrecision]:
    """DST-aware Google News RSS timestamp precision check.

    Converts ``pub_dt`` to ``America/Los_Angeles``. Only timestamps falling at
    exact local Pacific midnight (``00:00:00`` — PDT ``07:00 UTC`` in summer,
    PST ``08:00 UTC`` in winter) match the synthetic date-only pubDate pattern
    and are conservatively flagged ``date_only_ambiguous`` / ``date_only``.
    Winter ``07:00 UTC`` (23:00 PST) and summer ``08:00 UTC`` (01:00 PDT) are
    preserved as ``rss_pubdate_utc`` / ``minute_exact``.
    """
    utc = _to_utc(pub_dt)
    local_la = utc.astimezone(_LA)
    if local_la.hour == 0 and local_la.minute == 0 and local_la.second == 0:
        return "date_only_ambiguous", "date_only"
    return "rss_pubdate_utc", "minute_exact"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _build_record(
    *,
    title: str,
    summary: str,
    source_name: str,
    source_url: str,
    source_tier: SourceTier,
    license_note: str,
    published_at: datetime,
    raw_published_at: str | None = None,
    timestamp_quality: TimestampQuality,
    timestamp_precision: TimestampPrecision = "unknown",
    hint_symbol: str | None = None,
    is_earnings_release: bool = False,
    eps_estimate: float | None = None,
    eps_reported: float | None = None,
    numeric_surprise_pct: float | None = None,
    eps_surprise_quality: EPSSurpriseQuality = "not_applicable",
    eps_surprise_reliable: bool = True,
    eps_surprise_note: str | None = None,
    raw_meta: dict[str, Any] | None = None,
) -> NewsEventRecord:
    pub_utc = _to_utc(published_at)
    full_text = f"{title} {summary}"
    entities, symbols, market = extract_entities_and_symbols(full_text, hint_symbol=hint_symbol)
    primary_sym = hint_symbol or (symbols[0] if symbols else None)
    if primary_sym:
        market = market_for_symbol(primary_sym)
    cat: EventCategory = classify_event_category(full_text, is_earnings_release=is_earnings_release)
    expanded_syms = second_order_symbols_for(cat, primary_sym, symbols)
    low_title = title.lower()
    is_corr = any(low_title.startswith(m) or f" {m}" in low_title for m in _UPDATE_MARKERS)
    materiality = estimate_event_materiality(
        category=cat,
        source_tier=source_tier,
        affected_symbols=expanded_syms,
        numeric_surprise_pct=numeric_surprise_pct,
        eps_surprise_reliable=eps_surprise_reliable,
        is_correction=is_corr,
        timestamp_precision=timestamp_precision,
    )
    return NewsEventRecord(
        event_id=_new_id("evt"),
        content_hash=content_hash_for(title, source_name, pub_utc, primary_sym),
        dedup_group_id=dedup_group_id_for(title, pub_utc),
        title=title.strip(),
        summary=summary.strip(),
        source_name=source_name,
        source_url=source_url,
        source_tier=source_tier,
        license_note=license_note,
        published_at=pub_utc,
        ingested_at=_utc_now(),
        raw_published_at=raw_published_at or pub_utc.isoformat(),
        timestamp_quality=timestamp_quality,
        timestamp_precision=timestamp_precision,
        category=cat,
        primary_market=market,
        entities=entities,
        affected_symbols=expanded_syms,
        primary_symbol=primary_sym,
        materiality_score=materiality,
        source_reliability=default_source_reliability(source_tier),
        eps_estimate=eps_estimate,
        eps_reported=eps_reported,
        numeric_surprise_pct=numeric_surprise_pct,
        eps_surprise_quality=eps_surprise_quality,
        eps_surprise_reliable=eps_surprise_reliable,
        eps_surprise_note=eps_surprise_note,
        is_correction=is_corr,
        raw_meta=raw_meta or {},
    )


class NewsAdapter(Protocol):
    source_name: str

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]: ...


class YahooEarningsAdapter:
    """Historical & recent corporate earnings releases via yfinance."""

    source_name = "yahoo_earnings_dates"
    license_note = (
        "Yahoo Finance public ticker endpoint (personal research/paper-trading use; "
        "no redistribution or commercial licensing)."
    )

    def __init__(self, symbols: list[str], limit_per_symbol: int = 25) -> None:
        self._symbols = symbols
        self._limit = limit_per_symbol

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        events: list[NewsEventRecord] = []
        errors: list[str] = []
        for sym in self._symbols:
            try:
                df = yf.Ticker(sym).get_earnings_dates(limit=self._limit)
                if df is None or df.empty:
                    continue
                for ts, row in df.iterrows():
                    raw_ts = str(ts)
                    ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
                    ex_tz = _IST if sym.upper().endswith((".NS", ".BO")) else _NY
                    pub = _parse_exchange_local_to_utc(ts_dt, ex_tz)
                    if pub >= now:
                        continue
                    rep_raw = row.get("Reported EPS")
                    est_raw = row.get("EPS Estimate")
                    surp_raw = row.get("Surprise(%)")
                    rep = float(rep_raw) if pd.notna(rep_raw) else None
                    est = float(est_raw) if pd.notna(est_raw) else None
                    surp = float(surp_raw) if pd.notna(surp_raw) else None
                    if rep is None or not math.isfinite(rep):
                        continue
                    if est is not None and not math.isfinite(est):
                        est = None
                    if surp is not None and not math.isfinite(surp):
                        surp = None
                    surp, s_qual, s_reliable, s_note = assess_eps_surprise_quality(est, rep, surp)
                    est_txt = f"{est:.2f}" if est is not None else "N/A"
                    surp_txt = f"{surp:+.2f}%" if surp is not None else "N/A"
                    # Neutral factual headline — discovery bots do not judge trade direction.
                    title = f"{sym} quarterly EPS reported: {rep:.2f} vs est {est_txt} ({surp_txt})"
                    summary = (
                        f"Reported EPS release for {sym} on {pub.date().isoformat()}. "
                        f"Actual {rep:.2f}, consensus estimate {est_txt}, surprise {surp_txt} "
                        f"(quality={s_qual})."
                    )
                    prec: TimestampPrecision = (
                        "hour_approx" if (pub.minute == 0 and pub.second == 0) else "minute_exact"
                    )
                    events.append(
                        _build_record(
                            title=title,
                            summary=summary,
                            source_name=self.source_name,
                            source_url=f"https://finance.yahoo.com/quote/{sym}/",
                            source_tier="exchange_earnings",
                            license_note=self.license_note,
                            published_at=pub,
                            raw_published_at=raw_ts,
                            timestamp_quality="exact_exchange_release",
                            timestamp_precision=prec,
                            hint_symbol=sym,
                            is_earnings_release=True,
                            eps_estimate=est,
                            eps_reported=rep,
                            numeric_surprise_pct=surp,
                            eps_surprise_quality=s_qual,
                            eps_surprise_reliable=s_reliable,
                            eps_surprise_note=s_note,
                        )
                    )
            except Exception as exc:
                errors.append(f"{sym}: {type(exc).__name__}: {exc}")

        dates = sorted(e.published_at for e in events)
        status = "ok" if (events and not errors) else ("degraded" if events else "unavailable")
        health = DataHealthReport(
            source_name=self.source_name,
            status=status,  # type: ignore[arg-type]
            items_fetched=len(events),
            earliest_utc=dates[0].isoformat() if dates else None,
            latest_utc=dates[-1].isoformat() if dates else None,
            timestamp_quality="exact_exchange_release",
            coverage_note=(
                f"Historical reported earnings releases across {len(self._symbols)} "
                "NSE/US tickers (~2021-present)."
            ),
            license_note=self.license_note,
            error="; ".join(errors[:5]) if errors else None,
            checked_at=now,
        )
        return events, health


class YahooNewsAdapter:
    """Rolling recent ticker headlines via yfinance Ticker.news."""

    source_name = "yahoo_ticker_news"
    license_note = (
        "Yahoo Finance public ticker news feed (personal research/paper-trading use; "
        "rolling recent window only, no deep archive)."
    )

    def __init__(self, symbols: list[str]) -> None:
        self._symbols = symbols

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        events: list[NewsEventRecord] = []
        missing_ts = 0
        errors: list[str] = []
        for sym in self._symbols:
            try:
                raw_items = yf.Ticker(sym).news or []
                for item in raw_items:
                    content = item.get("content") if isinstance(item.get("content"), dict) else None
                    raw_pub = ""
                    if content is not None:
                        title = str(content.get("title") or "").strip()
                        summary = str(content.get("summary") or "").strip()
                        pub_str = content.get("pubDate")
                        raw_pub = str(pub_str or "")
                        url_obj = content.get("canonicalUrl") or content.get("clickThroughUrl")
                        url = str(url_obj.get("url") or "") if isinstance(url_obj, dict) else ""
                        pub_dt = (
                            datetime.fromisoformat(str(pub_str).replace("Z", "+00:00"))
                            if pub_str
                            else None
                        )
                    else:
                        title = str(item.get("title") or "").strip()
                        summary = str(item.get("publisher") or "").strip()
                        url = str(item.get("link") or "")
                        ts_val = item.get("providerPublishTime")
                        raw_pub = str(ts_val or "")
                        pub_dt = datetime.fromtimestamp(float(ts_val), tz=UTC) if ts_val else None
                    if not title:
                        continue
                    if pub_dt is None:
                        missing_ts += 1
                        continue
                    events.append(
                        _build_record(
                            title=title,
                            summary=summary,
                            source_name=self.source_name,
                            source_url=url,
                            source_tier="provider_news",
                            license_note=self.license_note,
                            published_at=pub_dt,
                            raw_published_at=raw_pub,
                            timestamp_quality="exact_provider_utc",
                            timestamp_precision="minute_exact",
                            hint_symbol=sym,
                        )
                    )
            except Exception as exc:
                errors.append(f"{sym}: {type(exc).__name__}: {exc}")

        dates = sorted(e.published_at for e in events)
        status = "ok" if (events and not errors) else ("degraded" if events else "unavailable")
        health = DataHealthReport(
            source_name=self.source_name,
            status=status,  # type: ignore[arg-type]
            items_fetched=len(events),
            missing_timestamps=missing_ts,
            earliest_utc=dates[0].isoformat() if dates else None,
            latest_utc=dates[-1].isoformat() if dates else None,
            timestamp_quality="exact_provider_utc",
            coverage_note=(
                f"Rolling recent headlines for {len(self._symbols)} symbols "
                "(NSE/US/Commodities/FX)."
            ),
            license_note=self.license_note,
            error="; ".join(errors[:5]) if errors else None,
            checked_at=now,
        )
        return events, health


class GoogleNewsRSSAdapter:
    """Google News RSS adapter preserving raw pubDate and flagging date-only stamps."""

    source_name = "google_news_rss"
    license_note = (
        "Google News public RSS feed metadata/titles only (publisher terms apply; "
        "no full-article scraping or redistribution)."
    )

    def __init__(
        self,
        queries: list[tuple[str, str, str, str | None]],
        *,
        timeout: float = 10.0,
    ) -> None:
        self._queries = queries
        self._timeout = timeout

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        events: list[NewsEventRecord] = []
        missing_ts = 0
        date_only_count = 0
        errors: list[str] = []
        with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
            for query, hl, gl, hint_sym in self._queries:
                try:
                    resp = client.get(
                        "https://news.google.com/rss/search",
                        params={"q": query, "hl": hl, "gl": gl, "ceid": f"{gl}:en"},
                    )
                    if resp.status_code != 200:
                        errors.append(f"{query[:30]}: HTTP {resp.status_code}")
                        continue
                    root = ET.fromstring(resp.text)
                    for item in root.findall(".//item"):
                        title = (item.findtext("title") or "").strip()
                        link = (item.findtext("link") or "").strip()
                        pub_raw = (item.findtext("pubDate") or "").strip()
                        src_el = item.find("source")
                        publisher = (src_el.text or "").strip() if src_el is not None else ""
                        if not title:
                            continue
                        if not pub_raw:
                            missing_ts += 1
                            continue
                        try:
                            pub_dt = _to_utc(email.utils.parsedate_to_datetime(pub_raw))
                        except Exception:
                            missing_ts += 1
                            continue
                        ts_qual, ts_prec = classify_google_rss_timestamp(pub_dt)
                        if ts_prec == "date_only":
                            date_only_count += 1
                        events.append(
                            _build_record(
                                title=title,
                                summary=f"Publisher: {publisher}" if publisher else "",
                                source_name=self.source_name,
                                source_url=link,
                                source_tier="rss_news",
                                license_note=self.license_note,
                                published_at=pub_dt,
                                raw_published_at=pub_raw,
                                timestamp_quality=ts_qual,
                                timestamp_precision=ts_prec,
                                hint_symbol=hint_sym,
                                raw_meta={"query": query, "publisher": publisher},
                            )
                        )
                except Exception as exc:
                    errors.append(f"{query[:30]}: {type(exc).__name__}: {exc}")

        dates = sorted(e.published_at for e in events)
        status = "ok" if (events and not errors) else ("degraded" if events else "unavailable")
        health = DataHealthReport(
            source_name=self.source_name,
            status=status,  # type: ignore[arg-type]
            items_fetched=len(events),
            missing_timestamps=missing_ts,
            earliest_utc=dates[0].isoformat() if dates else None,
            latest_utc=dates[-1].isoformat() if dates else None,
            timestamp_quality=f"mixed (date_only={date_only_count}/{len(events)})",
            coverage_note=(
                f"RSS headline search across {len(self._queries)} queries. "
                "07:00/08:00 UTC PST/PDT midnight pubDates tagged date_only_ambiguous."
            ),
            license_note=self.license_note,
            error="; ".join(errors[:5]) if errors else None,
            checked_at=now,
        )
        return events, health


class GDELTAdapter:
    """GDELT DOC 2.0 integration boundary (degrades cleanly on timeout)."""

    source_name = "gdelt_doc_v2"
    license_note = "GDELT Project public open dataset (attribution required)."

    def __init__(self, query: str = "Reliance OR NIFTY OR RBI", timeout: float = 5.0) -> None:
        self._query = query
        self._timeout = timeout

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        try:
            resp = httpx.get(
                "https://api.gdeltproject.org/api/v2/doc/doc",
                params={
                    "query": self._query,
                    "mode": "ArtList",
                    "maxrecords": 25,
                    "format": "json",
                },
                timeout=self._timeout,
                follow_redirects=True,
            )
            resp.raise_for_status()
            payload = resp.json()
            articles = payload.get("articles") or []
            events: list[NewsEventRecord] = []
            for art in articles:
                title = str(art.get("title") or "").strip()
                seendate = str(art.get("seendate") or "").strip()
                if not title or len(seendate) < 15:
                    continue
                pub_dt = datetime.strptime(seendate[:15], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
                events.append(
                    _build_record(
                        title=title,
                        summary=str(art.get("domain") or ""),
                        source_name=self.source_name,
                        source_url=str(art.get("url") or ""),
                        source_tier="gdelt",
                        license_note=self.license_note,
                        published_at=pub_dt,
                        raw_published_at=seendate,
                        timestamp_quality="exact_provider_utc",
                        timestamp_precision="minute_exact",
                    )
                )
            dates = sorted(e.published_at for e in events)
            return events, DataHealthReport(
                source_name=self.source_name,
                status="ok" if events else "degraded",
                items_fetched=len(events),
                earliest_utc=dates[0].isoformat() if dates else None,
                latest_utc=dates[-1].isoformat() if dates else None,
                timestamp_quality="exact_provider_utc",
                coverage_note="GDELT DOC 2.0 public article list.",
                license_note=self.license_note,
                checked_at=now,
            )
        except Exception as exc:
            return [], DataHealthReport(
                source_name=self.source_name,
                status="unavailable",
                timestamp_quality="exact_provider_utc",
                coverage_note="GDELT DOC 2.0 boundary unreachable from this network.",
                license_note=self.license_note,
                error=f"{type(exc).__name__}: {exc}",
                checked_at=now,
            )


class NSEAnnouncementsAdapter:
    """Official NSE India corporate announcements adapter (degrades cleanly on block/403)."""

    source_name = "nse_corporate_announcements"
    license_note = "NSE India public corporate filings feed (personal research use)."

    def __init__(self, *, timeout: float = 8.0, max_items: int = 40) -> None:
        self._timeout = timeout
        self._max_items = max_items

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json,text/plain,*/*",
            "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
        }
        try:
            with httpx.Client(
                timeout=self._timeout, follow_redirects=True, headers=headers
            ) as client:
                client.get("https://www.nseindia.com/")
                resp = client.get(
                    "https://www.nseindia.com/api/corporate-announcements",
                    params={"index": "equities"},
                )
                resp.raise_for_status()
                items = resp.json()
            if not isinstance(items, list):
                raise ValueError("Unexpected NSE announcements JSON format")
            events: list[NewsEventRecord] = []
            for row in items[: self._max_items]:
                if not isinstance(row, dict):
                    continue
                sym_raw = str(row.get("symbol") or "").strip().upper()
                desc = str(row.get("desc") or "").strip()
                att = str(row.get("attchmntText") or "").strip()
                dt_raw = str(row.get("an_dt") or "").strip()
                if not sym_raw or not (desc or att) or not dt_raw:
                    continue
                try:
                    naive_dt = datetime.strptime(dt_raw, "%d-%b-%Y %H:%M:%S")
                    # NSE an_dt is Indian exchange local time (Asia/Kolkata, IST).
                    pub_dt = _parse_exchange_local_to_utc(naive_dt, _IST)
                except ValueError:
                    continue
                sym = f"{sym_raw}.NS"
                title = f"{sym_raw}: {desc}" if desc else f"{sym_raw}: corporate announcement"
                events.append(
                    _build_record(
                        title=title,
                        summary=att[:600],
                        source_name=self.source_name,
                        source_url=str(row.get("attchmntFile") or ""),
                        source_tier="exchange_filing",
                        license_note=self.license_note,
                        published_at=pub_dt,
                        raw_published_at=dt_raw,
                        timestamp_quality="exact_exchange_release",
                        timestamp_precision="minute_exact",
                        hint_symbol=sym,
                        raw_meta={"nse_symbol": sym_raw, "desc": desc},
                    )
                )
            dates = sorted(e.published_at for e in events)
            return events, DataHealthReport(
                source_name=self.source_name,
                status="ok" if events else "degraded",
                items_fetched=len(events),
                earliest_utc=dates[0].isoformat() if dates else None,
                latest_utc=dates[-1].isoformat() if dates else None,
                timestamp_quality="exact_exchange_release",
                coverage_note="Official NSE equity corporate announcements.",
                license_note=self.license_note,
                checked_at=now,
            )
        except Exception as exc:
            return [], DataHealthReport(
                source_name=self.source_name,
                status="unavailable",
                timestamp_quality="exact_exchange_release",
                coverage_note="NSE public endpoint unavailable/rate-limited from this host.",
                license_note=self.license_note,
                error=f"{type(exc).__name__}: {exc}",
                checked_at=now,
            )


class BSEAnnouncementsAdapter:
    """Official BSE India corporate announcements RSS/API boundary (degrades cleanly)."""

    source_name = "bse_corporate_announcements"
    license_note = "BSE India public corporate disclosures (personal research use)."

    def __init__(self, *, timeout: float = 8.0, max_items: int = 30) -> None:
        self._timeout = timeout
        self._max_items = max_items

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        try:
            resp = httpx.get(
                "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w",
                params={
                    "strCat": "-1",
                    "strPrevDate": "",
                    "strScrip": "",
                    "strSearch": "P",
                    "strToDate": "",
                    "strType": "C",
                },
                headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.bseindia.com/"},
                timeout=self._timeout,
                follow_redirects=True,
            )
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("Table") if isinstance(payload, dict) else []
            events: list[NewsEventRecord] = []
            for row in (rows or [])[: self._max_items]:
                headline = str(row.get("HEADLINE") or row.get("NEWSSUB") or "").strip()
                dt_raw = str(row.get("NEWS_DT") or "").strip()
                if not headline or not dt_raw:
                    continue
                try:
                    parsed_dt = datetime.fromisoformat(dt_raw.replace("Z", "+00:00"))
                    # BSE NEWS_DT naive ISO timestamps are Asia/Kolkata (IST); aware kept intact.
                    pub_dt = _parse_exchange_local_to_utc(parsed_dt, _IST)
                except ValueError:
                    continue
                events.append(
                    _build_record(
                        title=headline,
                        summary=str(row.get("CATEGORYNAME") or ""),
                        source_name=self.source_name,
                        source_url=str(row.get("ATTACHMENTNAME") or ""),
                        source_tier="exchange_filing",
                        license_note=self.license_note,
                        published_at=pub_dt,
                        raw_published_at=dt_raw,
                        timestamp_quality="exact_exchange_release",
                        timestamp_precision="minute_exact",
                    )
                )
            dates = sorted(e.published_at for e in events)
            return events, DataHealthReport(
                source_name=self.source_name,
                status="ok" if events else "degraded",
                items_fetched=len(events),
                earliest_utc=dates[0].isoformat() if dates else None,
                latest_utc=dates[-1].isoformat() if dates else None,
                timestamp_quality="exact_exchange_release",
                coverage_note="Official BSE corporate announcements.",
                license_note=self.license_note,
                checked_at=now,
            )
        except Exception as exc:
            return [], DataHealthReport(
                source_name=self.source_name,
                status="unavailable",
                timestamp_quality="exact_exchange_release",
                coverage_note="BSE public endpoint unavailable from this host.",
                license_note=self.license_note,
                error=f"{type(exc).__name__}: {exc}",
                checked_at=now,
            )


class SECEdgarAdapter:
    """Official SEC EDGAR 8-K submissions adapter for liquid US equities."""

    source_name = "sec_edgar_8k"
    license_note = "US SEC EDGAR public domain filings (attribution & polite User-Agent required)."

    DEFAULT_CIKS: dict[str, str] = {
        "AAPL": "0000320193",
        "MSFT": "0000789019",
        "NVDA": "0001045810",
        "AMZN": "0001018724",
        "GOOGL": "0001652044",
        "META": "0001326801",
        "JPM": "0000019617",
        "XOM": "0000034088",
    }

    def __init__(
        self,
        symbol_ciks: dict[str, str] | None = None,
        *,
        user_agent: str = "NexusTradeResearch/2.0 (research@example.local)",
        max_per_symbol: int = 5,
        timeout: float = 8.0,
    ) -> None:
        self._ciks = symbol_ciks or dict(self.DEFAULT_CIKS)
        self._user_agent = user_agent
        self._max_per_symbol = max_per_symbol
        self._timeout = timeout

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        events: list[NewsEventRecord] = []
        errors: list[str] = []
        headers = {"User-Agent": self._user_agent, "Accept": "application/json"}
        with httpx.Client(timeout=self._timeout, headers=headers, follow_redirects=True) as client:
            for sym, cik in self._ciks.items():
                try:
                    resp = client.get(f"https://data.sec.gov/submissions/CIK{cik}.json")
                    resp.raise_for_status()
                    data = resp.json()
                    recent = data.get("filings", {}).get("recent", {})
                    forms = recent.get("form", [])
                    dates_list = recent.get("filingDate", [])
                    acc_dates = recent.get("acceptanceDateTime", [])
                    acc_nums = recent.get("accessionNumber", [])
                    descs = recent.get("primaryDocDescription", [])
                    items_list = recent.get("items", [])
                    added = 0
                    for idx, form in enumerate(forms):
                        if str(form) != "8-K":
                            continue
                        if added >= self._max_per_symbol:
                            break
                        acc_dt_raw = str(acc_dates[idx]) if idx < len(acc_dates) else ""
                        f_date = str(dates_list[idx]) if idx < len(dates_list) else ""
                        raw_pub = acc_dt_raw or f_date
                        if not raw_pub:
                            continue
                        try:
                            if acc_dt_raw:
                                parsed_acc = datetime.fromisoformat(
                                    acc_dt_raw.replace("Z", "+00:00")
                                )
                                pub_dt = _parse_exchange_local_to_utc(parsed_acc, _NY)
                                prec: TimestampPrecision = "minute_exact"
                            else:
                                pub_dt = datetime.fromisoformat(f_date).replace(tzinfo=UTC)
                                prec = "date_only"
                        except ValueError:
                            continue
                        acc = str(acc_nums[idx]).replace("-", "") if idx < len(acc_nums) else ""
                        item_codes = items_list[idx] if idx < len(items_list) else []
                        desc = str(descs[idx]) if idx < len(descs) else "Form 8-K"
                        tag = (
                            ", ".join(item_codes)
                            if isinstance(item_codes, list) and item_codes
                            else desc
                        )
                        title = f"{sym} SEC Form 8-K ({tag})"
                        summary = (
                            f"Official SEC 8-K filing for {sym} filed {f_date}. "
                            f"Items: {item_codes}."
                        )
                        url = (
                            f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/"
                            if acc
                            else f"https://www.sec.gov/edgar/browse/?CIK={cik}"
                        )
                        events.append(
                            _build_record(
                                title=title,
                                summary=summary,
                                source_name=self.source_name,
                                source_url=url,
                                source_tier="sec_filing",
                                license_note=self.license_note,
                                published_at=pub_dt,
                                raw_published_at=raw_pub,
                                timestamp_quality="exact_exchange_release"
                                if prec == "minute_exact"
                                else "date_only_ambiguous",
                                timestamp_precision=prec,
                                hint_symbol=sym,
                                raw_meta={"cik": cik, "form": form, "items": item_codes},
                            )
                        )
                        added += 1
                except Exception as exc:
                    errors.append(f"{sym}: {type(exc).__name__}: {exc}")

        dates = sorted(e.published_at for e in events)
        status = "ok" if (events and not errors) else ("degraded" if events else "unavailable")
        return (
            events,
            DataHealthReport(
                source_name=self.source_name,
                status=status,  # type: ignore[arg-type]
                items_fetched=len(events),
                earliest_utc=dates[0].isoformat() if dates else None,
                latest_utc=dates[-1].isoformat() if dates else None,
                timestamp_quality="exact_exchange_release",
                coverage_note=(
                    f"SEC EDGAR Form 8-K filings across {len(self._ciks)} US liquid tickers."
                ),
                license_note=self.license_note,
                error="; ".join(errors[:5]) if errors else None,
                checked_at=now,
            ),
        )


class CentralBankRSSAdapter:
    """Official Federal Reserve, RBI, and macro RSS releases."""

    source_name = "central_bank_macro_rss"
    license_note = "Official public central-bank press releases (attribution required)."

    DEFAULT_FEEDS: list[tuple[str, str, str | None]] = [
        ("https://www.federalreserve.gov/feeds/press_monetary.xml", "Federal Reserve", "SPY"),
        ("https://www.rbi.org.in/pressreleases_rss.xml", "RBI", "^NSEI"),
    ]

    def __init__(
        self,
        feeds: list[tuple[str, str, str | None]] | None = None,
        *,
        timeout: float = 8.0,
        max_per_feed: int = 20,
    ) -> None:
        self._feeds = feeds or list(self.DEFAULT_FEEDS)
        self._timeout = timeout
        self._max_per_feed = max_per_feed

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        events: list[NewsEventRecord] = []
        missing_ts = 0
        errors: list[str] = []
        with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
            for url, label, hint_sym in self._feeds:
                try:
                    resp = client.get(url)
                    resp.raise_for_status()
                    root = ET.fromstring(resp.text)
                    for item in root.findall(".//item")[: self._max_per_feed]:
                        title = (item.findtext("title") or "").strip()
                        desc = (item.findtext("description") or "").strip()
                        link = (item.findtext("link") or "").strip()
                        pub_raw = (item.findtext("pubDate") or "").strip()
                        if not title:
                            continue
                        if not pub_raw:
                            missing_ts += 1
                            continue
                        try:
                            pub_dt = _to_utc(email.utils.parsedate_to_datetime(pub_raw))
                        except Exception:
                            missing_ts += 1
                            continue
                        events.append(
                            _build_record(
                                title=f"[{label}] {title}",
                                summary=desc[:600],
                                source_name=self.source_name,
                                source_url=link,
                                source_tier="central_bank_official",
                                license_note=self.license_note,
                                published_at=pub_dt,
                                raw_published_at=pub_raw,
                                timestamp_quality="exact_exchange_release",
                                timestamp_precision="minute_exact",
                                hint_symbol=hint_sym,
                                raw_meta={"institution": label},
                            )
                        )
                except Exception as exc:
                    errors.append(f"{label}: {type(exc).__name__}: {exc}")

        dates = sorted(e.published_at for e in events)
        status = "ok" if (events and not errors) else ("degraded" if events else "unavailable")
        return (
            events,
            DataHealthReport(
                source_name=self.source_name,
                status=status,  # type: ignore[arg-type]
                items_fetched=len(events),
                missing_timestamps=missing_ts,
                earliest_utc=dates[0].isoformat() if dates else None,
                latest_utc=dates[-1].isoformat() if dates else None,
                timestamp_quality="exact_exchange_release",
                coverage_note="Official Federal Reserve & RBI monetary policy / press releases.",
                license_note=self.license_note,
                error="; ".join(errors[:5]) if errors else None,
                checked_at=now,
            ),
        )


class FixtureNewsAdapter:
    """Offline reproducible fixture adapter for deterministic unit/replay tests."""

    source_name = "offline_test_fixture"
    license_note = "Synthetic unit-test fixture (NOT historical market news)."

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = items

    def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
        now = _utc_now()
        events: list[NewsEventRecord] = []
        missing_ts = 0
        for raw in self._items:
            pub_raw = raw.get("published_at")
            if not pub_raw:
                missing_ts += 1
                continue
            pub_dt = (
                pub_raw
                if isinstance(pub_raw, datetime)
                else datetime.fromisoformat(str(pub_raw).replace("Z", "+00:00"))
            )
            events.append(
                _build_record(
                    title=str(raw["title"]),
                    summary=str(raw.get("summary", "")),
                    source_name=str(raw.get("source_name", self.source_name)),
                    source_url=str(raw.get("source_url", "")),
                    source_tier=raw.get("source_tier", "fixture"),
                    license_note=self.license_note,
                    published_at=pub_dt,
                    raw_published_at=str(pub_raw),
                    timestamp_quality=raw.get("timestamp_quality", "exact_provider_utc"),
                    timestamp_precision=raw.get("timestamp_precision", "minute_exact"),
                    hint_symbol=raw.get("symbol"),
                    is_earnings_release=bool(raw.get("is_earnings_release", False)),
                    eps_estimate=raw.get("eps_estimate"),
                    eps_reported=raw.get("eps_reported"),
                    numeric_surprise_pct=raw.get("numeric_surprise_pct"),
                )
            )
        dates = sorted(e.published_at for e in events)
        return events, DataHealthReport(
            source_name=self.source_name,
            status="ok",
            items_fetched=len(events),
            missing_timestamps=missing_ts,
            earliest_utc=dates[0].isoformat() if dates else None,
            latest_utc=dates[-1].isoformat() if dates else None,
            timestamp_quality="exact_provider_utc",
            coverage_note="Deterministic offline fixture for testing only.",
            license_note=self.license_note,
            checked_at=now,
        )


class IngestionPipeline:
    """Runs adapters with failure isolation, dedup, revisions, reliability & queueing."""

    def __init__(
        self,
        store: NewsTradingStore,
        near_dup_threshold: float = 0.72,
        enqueue_min_materiality: float = 0.55,
    ) -> None:
        self._store = store
        self._near_dup_threshold = near_dup_threshold
        self._enqueue_min_materiality = enqueue_min_materiality

    def _update_reliability(self, report: DataHealthReport) -> None:
        existing = {r.source_name: r for r in self._store.load_source_reliability()}
        prev = existing.get(report.source_name)
        now = _utc_now()
        total_runs = (prev.total_runs if prev else 0) + 1
        ok_runs = (prev.ok_runs if prev else 0) + (1 if report.status == "ok" else 0)
        deg_runs = (prev.degraded_runs if prev else 0) + (1 if report.status == "degraded" else 0)
        un_runs = (prev.unavailable_runs if prev else 0) + (
            1 if report.status == "unavailable" else 0
        )
        score = (ok_runs + 0.5 * deg_runs) / max(total_runs, 1)
        rec = SourceReliabilityRecord(
            source_name=report.source_name,
            total_runs=total_runs,
            ok_runs=ok_runs,
            degraded_runs=deg_runs,
            unavailable_runs=un_runs,
            total_fetched=(prev.total_fetched if prev else 0) + report.items_fetched,
            total_inserted=(prev.total_inserted if prev else 0) + report.items_inserted,
            total_duplicates=(prev.total_duplicates if prev else 0) + report.duplicates_skipped,
            total_missing_ts=(prev.total_missing_ts if prev else 0) + report.missing_timestamps,
            reliability_score=round(max(0.0, min(1.0, score)), 3),
            last_error=report.error,
            updated_at=now,
        )
        self._store.save_source_reliability(rec)

    def run_adapter(
        self,
        adapter: NewsAdapter,
        *,
        enqueue_material_events: bool = True,
    ) -> DataHealthReport:
        now = _utc_now()
        try:
            events, health = adapter.fetch()
        except Exception as exc:
            # Complete failure isolation between providers.
            health = DataHealthReport(
                source_name=getattr(adapter, "source_name", "unknown_adapter"),
                status="unavailable",
                error=f"{type(exc).__name__}: {exc}",
                coverage_note="Adapter raised unhandled exception; isolated cleanly.",
                checked_at=now,
            )
            self._store.save_data_health(health)
            self._update_reliability(health)
            return health

        inserted = 0
        deduped = 0
        for ev in events:
            existing_group = self._store.load_events_in_group(ev.dedup_group_id)
            near_match = next(
                (
                    prior
                    for prior in existing_group
                    if title_similarity(ev.title, prior.title) >= self._near_dup_threshold
                ),
                None,
            )
            if near_match is not None and ev.is_correction:
                ev = ev.model_copy(
                    update={
                        "revision_of_event_id": near_match.event_id,
                        "is_duplicate_alias": False,
                    }
                )
            elif near_match is not None:
                ev = ev.model_copy(update={"is_duplicate_alias": True})

            was_inserted = self._store.insert_event_if_new(ev)
            if was_inserted and not ev.is_duplicate_alias:
                inserted += 1
                if ev.revision_of_event_id:
                    self._store.save_event_revision(
                        EventRevisionRecord(
                            revision_id=_new_id("rev"),
                            original_event_id=ev.revision_of_event_id,
                            revised_event_id=ev.event_id,
                            reason="Correction/update matched prior event in 48h window.",
                            detected_at=now,
                        )
                    )
                if (
                    enqueue_material_events
                    and ev.materiality_score >= self._enqueue_min_materiality
                ):
                    self._store.enqueue_analysis(
                        PendingAnalysisItem(
                            queue_id=_new_id("q"),
                            event_id=ev.event_id,
                            status="pending_analysis",
                            priority=ev.materiality_score,
                            enqueued_at=now,
                            updated_at=now,
                        )
                    )
            else:
                deduped += 1

        final_health = health.model_copy(
            update={"items_inserted": inserted, "duplicates_skipped": deduped}
        )
        self._store.save_data_health(final_health)
        self._update_reliability(final_health)
        return final_health


class NewsMonitor:
    """Scheduled/one-shot discovery orchestrator isolating all provider failures."""

    def __init__(self, pipeline: IngestionPipeline, adapters: list[NewsAdapter]) -> None:
        self._pipeline = pipeline
        self._adapters = adapters

    def run_once(self, *, enqueue_material_events: bool = True) -> list[DataHealthReport]:
        reports: list[DataHealthReport] = []
        for adapter in self._adapters:
            reports.append(
                self._pipeline.run_adapter(adapter, enqueue_material_events=enqueue_material_events)
            )
        return reports


def default_news_universe_symbols() -> list[str]:
    """Expanded prioritized universe: NSE/India, US liquid leaders, Commodities, FX, Rates."""
    return [
        "^NSEI",
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "SBIN.NS",
        "LT.NS",
        "WIPRO.NS",
        "AXISBANK.NS",
        "KOTAKBANK.NS",
        "BAJFINANCE.NS",
        "BHARTIARTL.NS",
        "ITC.NS",
        "HCLTECH.NS",
        "SUNPHARMA.NS",
        "MARUTI.NS",
        "TATAMOTORS.NS",
        "SPY",
        "QQQ",
        "XLF",
        "XLK",
        "XLE",
        "SMH",
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "GOOGL",
        "META",
        "JPM",
        "BAC",
        "GS",
        "XOM",
        "CVX",
        "AVGO",
        "TSLA",
        "UNH",
        "LLY",
        "GC=F",
        "SI=F",
        "CL=F",
        "EURUSD=X",
        "USDINR=X",
        "^TNX",
    ]


def default_rss_queries() -> list[tuple[str, str, str, str | None]]:
    """Dated public RSS queries prioritized for NSE/India, US, Gold, Oil, and FX."""
    return [
        (
            "RBI interest rate OR repo rate Nifty after:2024-01-01 before:2026-12-31",
            "en-IN",
            "IN",
            "^NSEI",
        ),
        (
            "Reliance Industries OR TCS OR HDFC Bank results after:2025-01-01 before:2026-12-31",
            "en-IN",
            "IN",
            None,
        ),
        (
            "Federal Reserve FOMC rate decision SPY after:2024-01-01 before:2026-12-31",
            "en-US",
            "US",
            "SPY",
        ),
        (
            "US CPI inflation payrolls Treasury yield after:2025-01-01 before:2026-12-31",
            "en-US",
            "US",
            "SPY",
        ),
        (
            "gold price XAUUSD Fed inflation after:2025-01-01 before:2026-12-31",
            "en-US",
            "US",
            "GC=F",
        ),
        ("crude oil OPEC Brent WTI after:2025-01-01 before:2026-12-31", "en-US", "US", "CL=F"),
        ("EURUSD ECB USDINR forex after:2025-01-01 before:2026-12-31", "en-US", "US", "EURUSD=X"),
    ]


def default_earnings_symbols() -> list[str]:
    """Expanded liquid NSE & US tickers with historical reported earnings."""
    return [
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "SBIN.NS",
        "LT.NS",
        "WIPRO.NS",
        "AXISBANK.NS",
        "KOTAKBANK.NS",
        "BAJFINANCE.NS",
        "BHARTIARTL.NS",
        "ITC.NS",
        "HCLTECH.NS",
        "SUNPHARMA.NS",
        "MARUTI.NS",
        "TATAMOTORS.NS",
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "GOOGL",
        "META",
        "JPM",
        "BAC",
        "GS",
        "XOM",
        "CVX",
        "AVGO",
        "TSLA",
        "UNH",
        "LLY",
    ]
