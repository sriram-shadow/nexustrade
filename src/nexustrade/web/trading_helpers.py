"""Pure, testable helper functions for the Phase 13 Trading Dashboard.

Contains zero mock data and zero duplicated backend business logic.
Indicator overlays reuse Phase 3 ``nexustrade.indicators.IndicatorEngine`` directly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from nexustrade.core.models import OHLCV
from nexustrade.indicators import IndicatorEngine, IndicatorSpec

DEFAULT_MARKET_LABELS: dict[str, str] = {
    "india_equity": "NSE Equity",
    "india_fno": "NSE F&O",
    "us_equity": "US Equity",
    "forex": "Forex",
    "precious_metals": "Gold / Metals",
    "india_commodity": "Commodity",
    "crypto": "Crypto",
}

SUPPORTED_OVERLAY_INDICATORS: tuple[str, ...] = (
    "SMA 20",
    "EMA 21",
    "EMA 50",
    "Bollinger Bands",
    "VWAP",
)

SUPPORTED_OSCILLATORS: tuple[str, ...] = (
    "RSI 14",
    "MACD",
)


def safe_float(value: Any) -> float | None:
    """Parse finite non-bool numeric values; return None when unavailable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def format_optional_metric(
    value: Any,
    *,
    kind: str = "number",
    decimals: int = 2,
    currency: str = "$",
    suffix: str = "",
) -> str:
    """Format a metric value explicitly labeling missing values as 'Unavailable'."""
    parsed = safe_float(value)
    if parsed is None:
        return "Unavailable"
    if kind == "money":
        sign = "-" if parsed < 0 else ""
        return f"{sign}{currency}{abs(parsed):,.{decimals}f}"
    if kind == "percent":
        return f"{parsed:.{decimals}f}%"
    if kind == "int":
        return f"{int(round(parsed)):,}"
    return f"{parsed:,.{decimals}f}{suffix}"


def classify_quote_freshness(
    quote: Mapping[str, Any] | None,
    *,
    now: datetime | None = None,
    live_max_seconds: float = 120.0,
    delayed_max_seconds: float = 900.0,
    stale_max_seconds: float = 86_400.0,
) -> tuple[str, float | None]:
    """Classify a quote as live, delayed, stale, historical, or unavailable.

    Returns ``(status, age_seconds)``. Never marks missing or error responses as live.
    """
    if not isinstance(quote, Mapping) or "_error" in quote:
        return "unavailable", None

    last_px = safe_float(quote.get("last"))
    if last_px is None or last_px <= 0.0:
        return "unavailable", None

    age = safe_float(quote.get("age_seconds"))
    if age is None:
        ts_raw = quote.get("timestamp")
        if not ts_raw:
            return "historical", None
        try:
            ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            else:
                ts = ts.astimezone(UTC)
            ref_now = now.astimezone(UTC) if now and now.tzinfo else (
                now.replace(tzinfo=UTC) if now else datetime.now(UTC)
            )
            age = max(0.0, (ref_now - ts).total_seconds())
        except Exception:
            return "unavailable", None

    if age <= live_max_seconds:
        return "live", round(age, 1)
    if age <= delayed_max_seconds:
        return "delayed", round(age, 1)
    if age <= stale_max_seconds:
        return "stale", round(age, 1)
    return "historical", round(age, 1)


def extract_configured_watchlist(config_payload: Any) -> list[dict[str, str]]:
    """Extract configured watchlist instruments from GET /config response."""
    if not isinstance(config_payload, Mapping) or "_error" in config_payload:
        return []
    root = config_payload.get("config") if isinstance(config_payload.get("config"), Mapping) else config_payload
    markets = root.get("markets") if isinstance(root, Mapping) else None
    if not isinstance(markets, Mapping):
        return []

    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for market_key, settings in markets.items():
        if not isinstance(settings, Mapping):
            continue
        if settings.get("enabled") is False:
            continue
        symbols = settings.get("symbols")
        if not isinstance(symbols, Sequence) or isinstance(symbols, (str, bytes)):
            continue
        for raw_sym in symbols:
            sym = str(raw_sym).strip().upper()
            if not sym:
                continue
            mkt = str(market_key).strip().lower()
            if (sym, mkt) in seen:
                continue
            seen.add((sym, mkt))
            rows.append(
                {
                    "symbol": sym,
                    "market": mkt,
                    "market_label": DEFAULT_MARKET_LABELS.get(mkt, mkt),
                }
            )
    return rows


def parse_bars_to_ohlcv(
    raw_bars: Any,
    *,
    symbol: str,
    timeframe: str,
) -> list[OHLCV]:
    """Parse API bar dicts into validated core OHLCV objects, skipping invalid rows."""
    if not isinstance(raw_bars, list):
        return []
    parsed: list[OHLCV] = []
    for item in raw_bars:
        if not isinstance(item, Mapping):
            continue
        try:
            o = safe_float(item.get("open"))
            h = safe_float(item.get("high"))
            low = safe_float(item.get("low"))
            c = safe_float(item.get("close"))
            v = safe_float(item.get("volume"))
            ts_raw = item.get("timestamp")
            if None in (o, h, low, c) or o <= 0 or h <= 0 or low <= 0 or c <= 0 or not ts_raw:
                continue
            ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
            parsed.append(
                OHLCV(
                    timestamp=ts,
                    open=float(o),
                    high=float(h),
                    low=float(low),
                    close=float(c),
                    volume=float(v) if v is not None and v >= 0 else 0.0,
                    symbol=str(item.get("symbol") or symbol).strip().upper(),
                    timeframe=str(item.get("timeframe") or timeframe),
                    source=str(item.get("source") or "unknown"),
                )
            )
        except Exception:
            continue
    parsed.sort(key=lambda b: b.timestamp)
    return parsed


def compute_indicator_frame(
    bars: Sequence[OHLCV],
    overlays: Sequence[str] = (),
    oscillators: Sequence[str] = (),
) -> pd.DataFrame:
    """Build a chart-ready OHLCV DataFrame enriched via Phase 3 IndicatorEngine."""
    if not bars:
        return pd.DataFrame()

    df = pd.DataFrame(
        [
            {
                "timestamp": b.timestamp.isoformat(),
                "label": b.timestamp.strftime("%Y-%m-%d %H:%M"),
                "open": b.open,
                "close": b.close,
                "low": b.low,
                "high": b.high,
                "volume": b.volume,
                "source": b.source,
            }
            for b in bars
        ]
    )

    if not overlays and not oscillators:
        return df

    engine = IndicatorEngine()
    specs: list[IndicatorSpec] = []
    if "SMA 20" in overlays:
        specs.append(IndicatorSpec("sma", {"period": 20}))
    if "EMA 21" in overlays:
        specs.append(IndicatorSpec("ema", {"period": 21}))
    if "EMA 50" in overlays:
        specs.append(IndicatorSpec("ema", {"period": 50}))
    if "Bollinger Bands" in overlays:
        specs.append(IndicatorSpec("bollinger_bands", {"period": 20, "std_dev": 2.0}))
    if "VWAP" in overlays:
        specs.append(IndicatorSpec("vwap"))
    if "RSI 14" in oscillators:
        specs.append(IndicatorSpec("rsi", {"period": 14}))
    if "MACD" in oscillators:
        specs.append(IndicatorSpec("macd"))

    if not specs:
        return df

    try:
        res = engine.compute(list(bars), specs, deduplicate=True)
        series_map = res.series
    except Exception:
        return df

    col_map = {
        "sma_20": "sma_20",
        "ema_21": "ema_21",
        "ema_50": "ema_50",
        "bb_upper": "bb_upper",
        "bb_middle": "bb_middle",
        "bb_lower": "bb_lower",
        "vwap": "vwap",
        "rsi": "rsi_14",
        "macd": "macd",
        "macd_signal": "macd_signal",
        "macd_histogram": "macd_histogram",
    }
    for src_col, dst_col in col_map.items():
        values = series_map.get(src_col)
        if values is not None and len(values) == len(df):
            df[dst_col] = pd.to_numeric(values, errors="coerce")
    return df


def build_candlestick_option(
    df: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    overlays: Sequence[str] = (),
) -> dict[str, Any]:
    """Build an Apache ECharts candlestick + volume + indicator overlay option.

    Uses ``dataset.source`` with a DataFrame per Streamlit 1.67 ECharts best practice.
    """
    overlay_defs: list[tuple[str, str, str]] = [
        ("SMA 20", "sma_20", "#2563eb"),
        ("EMA 21", "ema_21", "#f59e0b"),
        ("EMA 50", "ema_50", "#8b5cf6"),
        ("VWAP", "vwap", "#0ea5e9"),
    ]
    series: list[dict[str, Any]] = [
        {
            "name": f"{symbol} ({timeframe})",
            "type": "candlestick",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "encode": {"x": "label", "y": ["open", "close", "low", "high"]},
            "itemStyle": {
                "color": "#16a34a",
                "color0": "#dc2626",
                "borderColor": "#16a34a",
                "borderColor0": "#dc2626",
            },
        },
        {
            "name": "Volume",
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "encode": {"x": "label", "y": "volume"},
            "itemStyle": {"color": "#64748b", "opacity": 0.45},
        },
    ]

    for label, col, color in overlay_defs:
        if label in overlays and col in df.columns:
            series.append(
                {
                    "name": label,
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "encode": {"x": "label", "y": col},
                    "showSymbol": False,
                    "smooth": False,
                    "lineStyle": {"width": 1.5, "color": color},
                }
            )

    if "Bollinger Bands" in overlays:
        for bb_name, bb_col, dash in (
            ("BB Upper", "bb_upper", "dashed"),
            ("BB Middle", "bb_middle", "dotted"),
            ("BB Lower", "bb_lower", "dashed"),
        ):
            if bb_col in df.columns:
                series.append(
                    {
                        "name": bb_name,
                        "type": "line",
                        "xAxisIndex": 0,
                        "yAxisIndex": 0,
                        "encode": {"x": "label", "y": bb_col},
                        "showSymbol": False,
                        "lineStyle": {"width": 1.1, "type": dash},
                    }
                )

    return {
        "animation": False,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
        "legend": {"top": 4, "type": "scroll"},
        "grid": [
            {"left": 60, "right": 24, "top": 40, "height": "55%"},
            {"left": 60, "right": 24, "top": "74%", "height": "14%"},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "axisLabel": {"show": False}},
            {"type": "category", "gridIndex": 1, "axisLabel": {"hideOverlap": True}},
        ],
        "yAxis": [
            {"scale": True, "gridIndex": 0, "splitArea": {"show": False}},
            {"scale": True, "gridIndex": 1, "splitNumber": 2, "axisLabel": {"show": True}},
        ],
        "dataZoom": [
            {"type": "inside", "xAxisIndex": [0, 1], "start": 0, "end": 100},
            {"type": "slider", "xAxisIndex": [0, 1], "bottom": 4, "height": 18, "start": 0, "end": 100},
        ],
        "dataset": {"source": df},
        "series": series,
    }


def compute_equity_and_drawdown(equity_points: Any) -> pd.DataFrame:
    """Compute running equity, peak, and drawdown % from real backend equity history."""
    if not isinstance(equity_points, list) or not equity_points:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for pt in equity_points:
        if not isinstance(pt, Mapping):
            continue
        eq = safe_float(pt.get("total_value") if "total_value" in pt else pt.get("equity"))
        ts = pt.get("timestamp")
        if eq is None or not ts:
            continue
        rows.append({"timestamp": str(ts), "equity": eq})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        return df
    df["peak"] = df["equity"].cummax()
    df["drawdown_pct"] = ((df["equity"] - df["peak"]) / df["peak"].where(df["peak"] > 0)) * 100.0
    return df


def filter_audit_records(
    records: Sequence[Mapping[str, Any]],
    *,
    query: str = "",
    level: str = "all",
    source: str = "all",
) -> list[dict[str, Any]]:
    """Filter combined audit events by search query, severity level, and source."""
    q = query.strip().lower()
    lvl = level.strip().lower()
    src = source.strip().lower()
    out: list[dict[str, Any]] = []
    for rec in records:
        rec_lvl = str(rec.get("level") or "info").lower()
        rec_src = str(rec.get("source") or "").lower()
        if lvl not in ("", "all") and rec_lvl != lvl:
            continue
        if src not in ("", "all") and rec_src != src:
            continue
        if q:
            haystack = " ".join(
                str(rec.get(k) or "")
                for k in ("symbol", "event_type", "category", "detail", "message", "order_id", "source", "verdict")
            ).lower()
            if q not in haystack:
                continue
        out.append(dict(rec))
    return out


def build_paper_order_payload(
    *,
    symbol: str,
    side: str,
    order_type: str,
    market: str,
    quantity: float | None,
    reference_price: float | None,
    limit_price: float | None,
    stop_price: float | None,
    stop_loss: float | None,
    take_profit: float | None,
    plan_id: str | None = None,
    timeframe: str = "1d",
    is_fno: bool | None = None,
    lot_size: float | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and construct a paper-order submission payload without fabricating values.

    Returns ``(payload, error_message)``.
    """
    sym = symbol.strip().upper()
    if not sym:
        return None, "Symbol is required."
    clean_plan = plan_id.strip() if isinstance(plan_id, str) and plan_id.strip() else None
    if not clean_plan and (stop_loss is None or stop_loss <= 0.0):
        return None, "Provide either a validated trade plan ID or an explicit protective stop-loss."
    if order_type in ("limit", "stop_limit") and (limit_price is None or limit_price <= 0.0):
        return None, f"{order_type} order requires a positive limit price."
    if order_type in ("stop", "stop_limit") and (stop_price is None or stop_price <= 0.0):
        return None, f"{order_type} order requires a positive stop trigger price."
    if market.strip().lower() == "india_fno" and is_fno is False:
        return None, "F&O validation cannot be disabled for market 'india_fno'."

    payload: dict[str, Any] = {
        "symbol": sym,
        "side": side,
        "order_type": order_type,
        "market": market.strip().lower(),
        "timeframe": timeframe,
    }
    if quantity is not None and quantity > 0:
        payload["quantity"] = float(quantity)
    if reference_price is not None and reference_price > 0:
        payload["reference_price"] = float(reference_price)
    if limit_price is not None and limit_price > 0:
        payload["limit_price"] = float(limit_price)
    if stop_price is not None and stop_price > 0:
        payload["stop_price"] = float(stop_price)
    if stop_loss is not None and stop_loss > 0:
        payload["stop_loss"] = float(stop_loss)
    if take_profit is not None and take_profit > 0:
        payload["take_profit"] = float(take_profit)
    if clean_plan:
        payload["plan_id"] = clean_plan
    if is_fno is not None:
        payload["is_fno"] = bool(is_fno)
    if lot_size is not None and lot_size > 0:
        payload["lot_size"] = float(lot_size)
    return payload, None
