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
    """Classify a quote as live, delayed, stale, last_known_closed, historical, or unavailable.

    Returns ``(status, age_seconds)``. Never marks missing, error, future-dated,
    or explicitly stale/closed-market quotes as live or delayed.
    """
    if not isinstance(quote, Mapping) or "_error" in quote:
        return "unavailable", None

    last_px = safe_float(quote.get("last"))
    if last_px is None or last_px <= 0.0:
        return "unavailable", None

    raw_age: float | None = None
    if quote.get("age_seconds") is not None:
        raw_age = safe_float(quote.get("age_seconds"))
        if raw_age is None or raw_age < 0.0:
            return "unavailable", None

    ts_age: float | None = None
    ts_raw = quote.get("timestamp")
    if ts_raw is not None and str(ts_raw).strip():
        try:
            ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            else:
                ts = ts.astimezone(UTC)
            ref_now = now.astimezone(UTC) if now and now.tzinfo else (
                now.replace(tzinfo=UTC) if now else datetime.now(UTC)
            )
            delta = (ref_now - ts).total_seconds()
            if delta < 0.0:
                return "unavailable", None
            ts_age = delta
        except Exception:
            return "unavailable", None

    if raw_age is not None and ts_age is not None:
        age: float | None = max(raw_age, ts_age)
    elif raw_age is not None:
        age = raw_age
    else:
        age = ts_age

    rounded_age = round(age, 1) if age is not None else None
    data_freshness = str(quote.get("data_freshness") or "").strip().lower()
    market_status = str(quote.get("market_status") or "").strip().lower()
    explicit_stale = quote.get("is_stale") is True

    if data_freshness == "last_known_closed" or (
        explicit_stale and market_status == "closed"
    ):
        return "last_known_closed", rounded_age

    if market_status == "closed":
        return "closed", rounded_age

    if explicit_stale:
        if age is not None and age > stale_max_seconds:
            return "historical", rounded_age
        return "stale", rounded_age

    if age is None:
        return "historical", None

    if age <= live_max_seconds:
        return "live", rounded_age
    if age <= delayed_max_seconds:
        return "delayed", rounded_age
    if age <= stale_max_seconds:
        return "stale", rounded_age
    return "historical", rounded_age


def extract_configured_watchlist(config_payload: Any) -> list[dict[str, str]]:
    """Extract configured watchlist instruments from GET /config response."""
    if not isinstance(config_payload, Mapping) or "_error" in config_payload:
        return []
    root = config_payload.get(
        "config"
    ) if isinstance(config_payload.get("config"), Mapping) else config_payload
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
            if (
                o is None
                or h is None
                or low is None
                or c is None
                or o <= 0
                or h <= 0
                or low <= 0
                or c <= 0
                or not ts_raw
            ):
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
    oscillators: Sequence[str] = (),
    price_lines: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a dark-themed Apache ECharts candlestick + volume + indicator option.

    Uses ``dataset.source`` with a DataFrame per Streamlit 1.67 ECharts best practice.
    Optionally appends a synchronized RSI/MACD oscillator sub-panel and horizontal
    ``price_lines`` (e.g. Entry, Stop-Loss, TP1, TP2 for Trade Setup charts).
    """
    has_rsi = "RSI 14" in oscillators and "rsi_14" in df.columns and df["rsi_14"].notna().any()
    has_macd = "MACD" in oscillators and "macd" in df.columns and df["macd"].notna().any()
    active_osc: list[str] = []
    if has_rsi:
        active_osc.append("rsi")
    if has_macd:
        active_osc.append("macd")

    # Dynamic vertical layout so candlesticks always dominate cleanly without axis overlap.
    if len(active_osc) == 0:
        grids = [
            {"left": 18, "right": 74, "top": 34, "height": "57%"},
            {"left": 18, "right": 74, "top": "70%", "height": "16%"},
        ]
        vol_grid_idx = 1
        osc_grid_indices: dict[str, int] = {}
        x_bottom_idx = 1
    elif len(active_osc) == 1:
        grids = [
            {"left": 18, "right": 74, "top": 32, "height": "43%"},
            {"left": 18, "right": 74, "top": "53%", "height": "12%"},
            {"left": 18, "right": 74, "top": "72%", "height": "15%"},
        ]
        vol_grid_idx = 1
        osc_grid_indices = {active_osc[0]: 2}
        x_bottom_idx = 2
    else:
        grids = [
            {"left": 18, "right": 74, "top": 30, "height": "36%"},
            {"left": 18, "right": 74, "top": "45%", "height": "10%"},
            {"left": 18, "right": 74, "top": "60%", "height": "11%"},
            {"left": 18, "right": 74, "top": "76%", "height": "12%"},
        ]
        vol_grid_idx = 1
        osc_grid_indices = {"rsi": 2, "macd": 3}
        x_bottom_idx = 3

    n_grids = len(grids)
    all_x_indices = list(range(n_grids))

    use_split_vol = "vol_up" in df.columns and "vol_dn" in df.columns

    candle_series: dict[str, Any] = {
        "name": f"{symbol} ({timeframe})",
        "type": "candlestick",
        "xAxisIndex": 0,
        "yAxisIndex": 0,
        "encode": {"x": "label", "y": ["open", "close", "low", "high"]},
        "itemStyle": {
            "color": "#10B981",
            "color0": "#EF4444",
            "borderColor": "#10B981",
            "borderColor0": "#EF4444",
        },
    }

    if price_lines:
        mark_data: list[dict[str, Any]] = []
        for pl in price_lines:
            val = safe_float(pl.get("price"))
            if val is None or val <= 0:
                continue
            label = str(pl.get("label") or "Level")
            color = str(pl.get("color") or "#60A5FA")
            line_type = str(pl.get("line_type") or "dashed")
            mark_data.append(
                {
                    "yAxis": val,
                    "name": label,
                    "lineStyle": {"color": color, "width": 1.6, "type": line_type},
                    "label": {
                        "show": True,
                        "position": "insideEndTop",
                        "formatter": f"{label}: {val:.2f}",
                        "color": "#F8FAFC",
                        "backgroundColor": color,
                        "padding": [2, 6],
                        "borderRadius": 3,
                        "fontSize": 10,
                    },
                }
            )
        if mark_data:
            candle_series["markLine"] = {
                "symbol": ["none", "none"],
                "silent": True,
                "animation": False,
                "data": mark_data,
            }

    series: list[dict[str, Any]] = [candle_series]
    if use_split_vol:
        series.extend(
            [
                {
                    "name": "Vol (Up)",
                    "type": "bar",
                    "stack": "vol",
                    "xAxisIndex": vol_grid_idx,
                    "yAxisIndex": vol_grid_idx,
                    "encode": {"x": "label", "y": "vol_up"},
                    "itemStyle": {"color": "rgba(16, 185, 129, 0.45)"},
                },
                {
                    "name": "Vol (Down)",
                    "type": "bar",
                    "stack": "vol",
                    "xAxisIndex": vol_grid_idx,
                    "yAxisIndex": vol_grid_idx,
                    "encode": {"x": "label", "y": "vol_dn"},
                    "itemStyle": {"color": "rgba(239, 68, 68, 0.45)"},
                },
            ]
        )
    else:
        series.append(
            {
                "name": "Volume",
                "type": "bar",
                "xAxisIndex": vol_grid_idx,
                "yAxisIndex": vol_grid_idx,
                "encode": {"x": "label", "y": "volume"},
                "itemStyle": {"color": "rgba(100, 116, 139, 0.45)"},
            }
        )

    overlay_defs: list[tuple[str, str, str]] = [
        ("SMA 20", "sma_20", "#3B82F6"),
        ("EMA 21", "ema_21", "#F59E0B"),
        ("EMA 50", "ema_50", "#A855F7"),
        ("VWAP", "vwap", "#06B6D4"),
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
                    "lineStyle": {"width": 1.6, "color": color},
                }
            )

    if "Bollinger Bands" in overlays:
        for bb_name, bb_col, dash, bb_color in (
            ("BB Upper", "bb_upper", "dashed", "rgba(148, 163, 184, 0.75)"),
            ("BB Middle", "bb_middle", "dotted", "rgba(148, 163, 184, 0.55)"),
            ("BB Lower", "bb_lower", "dashed", "rgba(148, 163, 184, 0.75)"),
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
                        "lineStyle": {"width": 1.1, "type": dash, "color": bb_color},
                    }
                )

    x_axes: list[dict[str, Any]] = []
    y_axes: list[dict[str, Any]] = [
        {
            "scale": True,
            "gridIndex": 0,
            "position": "right",
            "splitLine": {"lineStyle": {"color": "#1E293B", "width": 1}},
            "axisLabel": {"color": "#94A3B8", "fontSize": 11},
        },
        {
            "scale": True,
            "gridIndex": vol_grid_idx,
            "position": "right",
            "splitNumber": 2,
            "splitLine": {"show": False},
            "axisLabel": {"color": "#64748B", "fontSize": 10, "showMaxLabel": False},
        },
    ]

    for gi in range(n_grids):
        x_axes.append(
            {
                "type": "category",
                "gridIndex": gi,
                "axisLine": {"lineStyle": {"color": "#243044"}},
                "axisTick": {"show": gi == x_bottom_idx},
                "axisLabel": {
                    "show": gi == x_bottom_idx,
                    "hideOverlap": True,
                    "color": "#94A3B8",
                    "fontSize": 10,
                },
                "splitLine": {"show": False},
            }
        )

    if "rsi" in osc_grid_indices:
        gidx = osc_grid_indices["rsi"]
        y_axes.append(
            {
                "gridIndex": gidx,
                "position": "right",
                "min": 0,
                "max": 100,
                "splitNumber": 2,
                "splitLine": {"lineStyle": {"color": "#1E293B", "type": "dashed"}},
                "axisLabel": {"color": "#64748B", "fontSize": 10, "showMaxLabel": False},
            }
        )
        series.append(
            {
                "name": "RSI 14",
                "type": "line",
                "xAxisIndex": gidx,
                "yAxisIndex": gidx,
                "encode": {"x": "label", "y": "rsi_14"},
                "showSymbol": False,
                "lineStyle": {"width": 1.5, "color": "#38BDF8"},
                "markLine": {
                    "symbol": ["none", "none"],
                    "silent": True,
                    "lineStyle": {"type": "dashed", "width": 1},
                    "data": [
                        {"yAxis": 70, "lineStyle": {"color": "rgba(239,68,68,0.5)"}},
                        {"yAxis": 30, "lineStyle": {"color": "rgba(16,185,129,0.5)"}},
                    ],
                },
            }
        )

    if "macd" in osc_grid_indices:
        gidx = osc_grid_indices["macd"]
        y_axes.append(
            {
                "scale": True,
                "gridIndex": gidx,
                "position": "right",
                "splitNumber": 2,
                "splitLine": {"lineStyle": {"color": "#1E293B", "type": "dashed"}},
                "axisLabel": {"color": "#64748B", "fontSize": 10},
            }
        )
        if "macd_histogram" in df.columns:
            series.append(
                {
                    "name": "MACD Hist",
                    "type": "bar",
                    "xAxisIndex": gidx,
                    "yAxisIndex": gidx,
                    "encode": {"x": "label", "y": "macd_histogram"},
                    "itemStyle": {"color": "rgba(148, 163, 184, 0.55)"},
                }
            )
        series.append(
            {
                "name": "MACD",
                "type": "line",
                "xAxisIndex": gidx,
                "yAxisIndex": gidx,
                "encode": {"x": "label", "y": "macd"},
                "showSymbol": False,
                "lineStyle": {"width": 1.4, "color": "#60A5FA"},
            }
        )
        if "macd_signal" in df.columns:
            series.append(
                {
                    "name": "Signal",
                    "type": "line",
                    "xAxisIndex": gidx,
                    "yAxisIndex": gidx,
                    "encode": {"x": "label", "y": "macd_signal"},
                    "showSymbol": False,
                    "lineStyle": {"width": 1.2, "color": "#F59E0B"},
                }
            )

    default_start = 0 if len(df) <= 120 else round((1.0 - 120.0 / len(df)) * 100.0, 1)
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "cross", "lineStyle": {"color": "#475569"}},
            "backgroundColor": "#111827",
            "borderColor": "#2D3B52",
            "textStyle": {"color": "#E6EDF5", "fontSize": 12},
        },
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "legend": {
            "top": 2,
            "left": 8,
            "type": "scroll",
            "textStyle": {"color": "#94A3B8", "fontSize": 11},
        },
        "grid": grids,
        "xAxis": x_axes,
        "yAxis": y_axes,
        "dataZoom": [
            {"type": "inside", "xAxisIndex": all_x_indices, "start": default_start, "end": 100},
            {
                "type": "slider",
                "xAxisIndex": all_x_indices,
                "bottom": 4,
                "height": 18,
                "start": default_start,
                "end": 100,
                "borderColor": "#243044",
                "backgroundColor": "#0F1522",
                "fillerColor": "rgba(59, 130, 246, 0.18)",
                "textStyle": {"color": "#94A3B8"},
            },
        ],
        "dataset": {"source": df},
        "series": series,
    }


def add_volume_direction_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Append ``vol_up`` and ``vol_dn`` columns for green/red volume bars."""
    if df.empty or not {"open", "close", "volume"}.issubset(df.columns):
        return df
    out = df.copy()
    out["vol_up"] = out["volume"].where(out["close"] >= out["open"], 0.0)
    out["vol_dn"] = out["volume"].where(out["close"] < out["open"], 0.0)
    return out


def estimate_market_session_status(
    market: str,
    *,
    now: datetime | None = None,
) -> tuple[str, str]:
    """Return a deterministic ``(status, detail)`` tuple for a market session."""
    from zoneinfo import ZoneInfo

    ref = now.astimezone(UTC) if (now and now.tzinfo) else (
        now.replace(tzinfo=UTC) if now else datetime.now(UTC)
    )
    mkt = market.strip().lower()
    if mkt == "crypto":
        return "24/7 OPEN", "Continuous global spot session"
    if mkt == "forex":
        wd = ref.weekday()  # Mon=0 .. Sun=6
        hr = ref.hour + ref.minute / 60.0
        if wd == 5 or (wd == 4 and hr >= 22.0) or (wd == 6 and hr < 22.0):
            return "CLOSED", "FX weekend close (reopens Sun 22:00 UTC)"
        return "OPEN", "FX global interbank session"
    if mkt in ("precious_metals", "commodity"):
        wd = ref.weekday()
        hr = ref.hour + ref.minute / 60.0
        if wd == 5 or (wd == 4 and hr >= 21.0) or (wd == 6 and hr < 22.0):
            return "CLOSED", "Metals weekend break"
        return "OPEN", "Spot metals session (approximate)"
    if mkt in ("india_equity", "india_fno"):
        local = ref.astimezone(ZoneInfo("Asia/Kolkata"))
        if local.weekday() >= 5:
            return "CLOSED", "NSE weekend"
        mins = local.hour * 60 + local.minute
        if 9 * 60 + 15 <= mins < 15 * 60 + 30:
            return "OPEN", f"NSE regular ({local.strftime('%H:%M IST')})"
        if 9 * 60 <= mins < 9 * 60 + 15:
            return "PRE-OPEN", f"NSE pre-open ({local.strftime('%H:%M IST')})"
        return "CLOSED", f"NSE closed ({local.strftime('%H:%M IST')})"
    if mkt == "us_equity":
        local = ref.astimezone(ZoneInfo("America/New_York"))
        if local.weekday() >= 5:
            return "CLOSED", "US equity weekend"
        mins = local.hour * 60 + local.minute
        if 9 * 60 + 30 <= mins < 16 * 60:
            return "OPEN", f"US regular ({local.strftime('%H:%M ET')})"
        if (4 * 60 <= mins < 9 * 60 + 30) or (16 * 60 <= mins < 20 * 60):
            return "EXTENDED", f"US extended hours ({local.strftime('%H:%M ET')})"
        return "CLOSED", f"US closed ({local.strftime('%H:%M ET')})"
    return "UNKNOWN", "Session schedule not defined"


def classify_system_state(
    health: Any,
    runtime_snap: Any,
) -> tuple[str, str, str]:
    """Classify workstation state into ``(label, color, explanation)``.

    Explicitly separates a stopped runtime from an unreachable backend.
    """
    if not isinstance(health, Mapping) or "_error" in health:
        return (
            "BACKEND UNREACHABLE",
            "red",
            "FastAPI backend could not be reached. Start the API server or check "
            "NEXUSTRADE_API_URL.",
        )
    if not isinstance(runtime_snap, Mapping) or "_error" in runtime_snap:
        return (
            "AUTH / RUNTIME ERROR",
            "orange",
            "Backend responded to health checks, but /runtime returned an error (check API token).",
        )
    if runtime_snap.get("kill_switch_engaged"):
        return (
            "KILL SWITCH ENGAGED",
            "red",
            "Manual kill switch is active — all new orders are blocked.",
        )
    if runtime_snap.get("is_paused"):
        return (
            "RUNTIME PAUSED",
            "orange",
            "Paper-trading runtime is paused — no scheduled entries run.",
        )
    if runtime_snap.get("loop_running"):
        return (
            "RUNTIME LIVE",
            "green",
            "Automated paper-analysis loop is running (manual approval still required).",
        )
    return (
        "RUNTIME STOPPED",
        "blue",
        "Backend is healthy. Automated trading loop is stopped; charts and research remain "
        "available.",
    )


def extract_ohlcv_summary(bars: Sequence[OHLCV]) -> dict[str, Any]:
    """Compute real period summary stats from OHLCV candles without fabrication."""
    if not bars:
        return {}
    first = bars[0]
    last = bars[-1]
    prev_close = bars[-2].close if len(bars) >= 2 else first.open
    bar_chg_pct = ((last.close - prev_close) / prev_close) * 100.0 if prev_close > 0 else None
    period_chg_pct = ((last.close - first.open) / first.open) * 100.0 if first.open > 0 else None
    return {
        "open": last.open,
        "high": max(b.high for b in bars),
        "low": min(b.low for b in bars),
        "close": last.close,
        "volume": last.volume,
        "avg_volume": sum(b.volume for b in bars) / len(bars),
        "bar_change_pct": bar_chg_pct,
        "period_change_pct": period_chg_pct,
        "count": len(bars),
        "source": last.source,
        "last_timestamp": last.timestamp.isoformat(),
    }


def compute_daily_pnl_series(
    closed_trades: Any,
    equity_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute real daily P&L from closed trades, falling back to equity deltas."""
    if isinstance(closed_trades, list) and closed_trades:
        rows: list[dict[str, Any]] = []
        for t in closed_trades:
            if not isinstance(t, Mapping):
                continue
            pnl = safe_float(t.get("net_pnl"))
            ts = t.get("closed_at") or t.get("timestamp")
            if pnl is None or not ts:
                continue
            rows.append({"day": str(ts)[:10], "pnl": pnl})
        if rows:
            df = pd.DataFrame(rows).groupby("day", as_index=False)["pnl"].sum().sort_values("day")
            df["cum_pnl"] = df["pnl"].cumsum()
            return df
    if (
        equity_df is not None
        and not equity_df.empty
        and {"timestamp", "equity"}.issubset(equity_df.columns)
    ):
        work = equity_df.copy()
        work["day"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
        daily = work.dropna(subset=["day"]).groupby("day", as_index=False)[(
            "equity"
        )].last().sort_values("day")
        if len(daily) >= 2:
            daily["pnl"] = daily["equity"].diff().fillna(0.0)
            daily["cum_pnl"] = daily["pnl"].cumsum()
            return daily[["day", "pnl", "cum_pnl"]]
    return pd.DataFrame()


def compute_position_exposure(positions: Any) -> dict[str, Any]:
    """Compute gross exposure and top-position concentration from real open positions."""
    if not isinstance(positions, list) or not positions:
        return {"gross_exposure": 0.0, "top_symbol": None, "top_weight_pct": None, "items": []}
    items: list[dict[str, Any]] = []
    for p in positions:
        if not isinstance(p, Mapping):
            continue
        qty = abs(safe_float(p.get("quantity")) or 0.0)
        px = safe_float(p.get("current_price")) or safe_float(p.get("avg_entry_price")) or 0.0
        notional = qty * px
        if notional > 0:
            items.append(
                {
                    "symbol": str(p.get("symbol") or "UNKNOWN"),
                    "notional": notional,
                    "market": str(p.get("market") or "unknown"),
                }
            )
    gross = sum(i["notional"] for i in items)
    if gross <= 0:
        return {"gross_exposure": 0.0, "top_symbol": None, "top_weight_pct": None, "items": []}
    items.sort(key=lambda i: i["notional"], reverse=True)
    for i in items:
        i["weight_pct"] = round(i["notional"] / gross * 100.0, 2)
    return {
        "gross_exposure": gross,
        "top_symbol": items[0]["symbol"],
        "top_weight_pct": items[0]["weight_pct"],
        "items": items,
    }


def build_equity_drawdown_option(df_eq: pd.DataFrame) -> dict[str, Any]:
    """Build synchronized dark ECharts equity + drawdown chart."""
    work = df_eq.copy()
    work["label"] = pd.to_datetime(work["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M")
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "cross"},
            "backgroundColor": "#111827",
            "borderColor": "#2D3B52",
            "textStyle": {"color": "#E6EDF5"},
        },
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "legend": {"top": 2, "textStyle": {"color": "#94A3B8", "fontSize": 11}},
        "grid": [
            {"left": 66, "right": 20, "top": 32, "height": "48%"},
            {"left": 66, "right": 20, "top": "66%", "height": "20%"},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "axisLabel": {"show": False}},
            {
                "type": "category",
                "gridIndex": 1,
                "axisLabel": {"hideOverlap": True, "color": "#94A3B8", "fontSize": 10},
            },
        ],
        "yAxis": [
            {
                "scale": True,
                "gridIndex": 0,
                "splitLine": {"lineStyle": {"color": "#1E293B"}},
                "axisLabel": {"color": "#94A3B8"},
            },
            {
                "scale": True,
                "gridIndex": 1,
                "splitNumber": 2,
                "splitLine": {"lineStyle": {"color": "#1E293B"}},
                "axisLabel": {"color": "#94A3B8", "formatter": "{value}%"},
            },
        ],
        "dataZoom": [{"type": "inside", "xAxisIndex": [0, 1]}],
        "dataset": {"source": work[["label", "equity", "drawdown_pct"]]},
        "series": [
            {
                "name": "Equity",
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "encode": {"x": "label", "y": "equity"},
                "showSymbol": False,
                "lineStyle": {"color": "#3B82F6", "width": 2},
                "areaStyle": {"color": "rgba(59, 130, 246, 0.14)"},
            },
            {
                "name": "Drawdown %",
                "type": "line",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "encode": {"x": "label", "y": "drawdown_pct"},
                "showSymbol": False,
                "lineStyle": {"color": "#EF4444", "width": 1.5},
                "areaStyle": {"color": "rgba(239, 68, 68, 0.18)"},
            },
        ],
    }


def build_daily_pnl_option(daily_df: pd.DataFrame) -> dict[str, Any]:
    """Build ECharts daily P&L bar chart (emerald positive, crimson negative)."""
    work = daily_df.copy()
    work["pos_pnl"] = work["pnl"].where(work["pnl"] >= 0, 0.0)
    work["neg_pnl"] = work["pnl"].where(work["pnl"] < 0, 0.0)
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": "#111827",
            "borderColor": "#2D3B52",
            "textStyle": {"color": "#E6EDF5"},
        },
        "legend": {"top": 2, "textStyle": {"color": "#94A3B8", "fontSize": 11}},
        "grid": {"left": 58, "right": 20, "top": 32, "bottom": 28},
        "xAxis": {"type": "category", "axisLabel": {"color": "#94A3B8", "fontSize": 10}},
        "yAxis": {
            "type": "value",
            "splitLine": {"lineStyle": {"color": "#1E293B"}},
            "axisLabel": {"color": "#94A3B8"},
        },
        "dataset": {"source": work[["day", "pos_pnl", "neg_pnl", "cum_pnl"]]},
        "series": [
            {
                "name": "Gain",
                "type": "bar",
                "stack": "pnl",
                "encode": {"x": "day", "y": "pos_pnl"},
                "itemStyle": {"color": "#10B981"},
            },
            {
                "name": "Loss",
                "type": "bar",
                "stack": "pnl",
                "encode": {"x": "day", "y": "neg_pnl"},
                "itemStyle": {"color": "#EF4444"},
            },
            {
                "name": "Cumulative",
                "type": "line",
                "encode": {"x": "day", "y": "cum_pnl"},
                "showSymbol": False,
                "lineStyle": {"color": "#60A5FA", "width": 2},
            },
        ],
    }


def build_exposure_breakdown_option(positions: Any, cash: float | None = None) -> dict[str, Any]:
    """Build ECharts donut chart of real portfolio allocation (cash + open positions)."""
    exp = compute_position_exposure(positions)
    data = [{"name": item["symbol"], "value": round(item["notional"], 2)} for item in exp["items"]]
    if cash is not None and cash > 0:
        data.append({"name": "Cash", "value": round(float(cash), 2)})
    if not data:
        return {}
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}: ${c} ({d}%)",
            "backgroundColor": "#111827",
            "borderColor": "#2D3B52",
            "textStyle": {"color": "#E6EDF5"},
        },
        "legend": {
            "bottom": 0,
            "type": "scroll",
            "textStyle": {"color": "#94A3B8", "fontSize": 11},
        },
        "series": [
            {
                "name": "Allocation",
                "type": "pie",
                "radius": ["50%", "74%"],
                "center": ["50%", "44%"],
                "avoidLabelOverlap": True,
                "itemStyle": {"borderRadius": 4, "borderColor": "#0B0F17", "borderWidth": 2},
                "label": {"show": False},
                "data": data,
            }
        ],
    }


def build_committee_votes_option(opinions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build ECharts horizontal bar chart for 4-agent self-assessed confidence & direction."""
    if not opinions:
        return {}
    rows: list[dict[str, Any]] = []
    for idx, op in enumerate(opinions):
        name = str(op.get("agent_name") or op.get("role") or f"Agent {idx + 1}")
        verdict = str(op.get("verdict") or "INSUFFICIENT_DATA").upper()
        conf = safe_float(op.get("confidence"))
        if conf is None:
            conf_pct = 0.0
        else:
            conf_pct = conf * 100.0 if conf <= 1.0 else conf
        rows.append(
            {
                "agent": f"{name} ({verdict})",
                "buy_conf": round(conf_pct, 1) if "BUY" in verdict else 0.0,
                "sell_conf": round(-conf_pct, 1) if "SELL" in verdict else 0.0,
                "hold_conf": round(conf_pct, 1) if verdict == "HOLD" else 0.0,
            }
        )
    df = pd.DataFrame(rows)
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "backgroundColor": "#111827",
            "borderColor": "#2D3B52",
            "textStyle": {"color": "#E6EDF5"},
        },
        "legend": {"top": 0, "textStyle": {"color": "#94A3B8", "fontSize": 11}},
        "grid": {"left": 180, "right": 24, "top": 28, "bottom": 24},
        "xAxis": {
            "type": "value",
            "min": -100,
            "max": 100,
            "axisLabel": {"color": "#94A3B8", "formatter": "{value}%"},
            "splitLine": {"lineStyle": {"color": "#1E293B"}},
        },
        "yAxis": {"type": "category", "axisLabel": {"color": "#CBD5E1", "fontSize": 11}},
        "dataset": {"source": df},
        "series": [
            {
                "name": "Bullish (BUY)",
                "type": "bar",
                "stack": "vote",
                "encode": {"x": "buy_conf", "y": "agent"},
                "itemStyle": {"color": "#10B981"},
            },
            {
                "name": "Bearish (SELL)",
                "type": "bar",
                "stack": "vote",
                "encode": {"x": "sell_conf", "y": "agent"},
                "itemStyle": {"color": "#EF4444"},
            },
            {
                "name": "Neutral (HOLD)",
                "type": "bar",
                "stack": "vote",
                "encode": {"x": "hold_conf", "y": "agent"},
                "itemStyle": {"color": "#64748B"},
            },
        ],
    }


def build_trade_distribution_option(trades: Any) -> dict[str, Any]:
    """Build ECharts trade P&L distribution histogram from real trade records."""
    if not isinstance(trades, list) or not trades:
        return {}
    vals: list[float] = []
    for t in trades:
        if not isinstance(t, Mapping):
            continue
        v = safe_float(t.get("pnl") if "pnl" in t else t.get("net_pnl"))
        if v is not None:
            vals.append(v)
    if not vals:
        return {}
    labels = [f"T{i + 1}" for i in range(len(vals))]
    df = pd.DataFrame(
        {
            "trade": labels,
            "win": [round(v, 2) if v >= 0 else 0.0 for v in vals],
            "loss": [round(v, 2) if v < 0 else 0.0 for v in vals],
        }
    )
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": "#111827",
            "borderColor": "#2D3B52",
            "textStyle": {"color": "#E6EDF5"},
        },
        "grid": {"left": 56, "right": 18, "top": 24, "bottom": 28},
        "xAxis": {"type": "category", "axisLabel": {"color": "#94A3B8", "fontSize": 10}},
        "yAxis": {
            "type": "value",
            "splitLine": {"lineStyle": {"color": "#1E293B"}},
            "axisLabel": {"color": "#94A3B8"},
        },
        "dataset": {"source": df},
        "series": [
            {
                "name": "Win P&L",
                "type": "bar",
                "stack": "t",
                "encode": {"x": "trade", "y": "win"},
                "itemStyle": {"color": "#10B981"},
            },
            {
                "name": "Loss P&L",
                "type": "bar",
                "stack": "t",
                "encode": {"x": "trade", "y": "loss"},
                "itemStyle": {"color": "#EF4444"},
            },
        ],
    }


def build_series_comparison_option(series_map: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """Build ECharts multi-line overlay comparing strategy equity curves."""
    valid = {k: [safe_float(v) for v in vals] for k, vals in series_map.items() if vals}
    if not valid:
        return {}
    max_len = max(len(v) for v in valid.values())
    data: dict[str, Any] = {"step": [str(i) for i in range(max_len)]}
    for name, vals in valid.items():
        padded = list(vals) + [None] * (max_len - len(vals))
        data[name] = padded
    df = pd.DataFrame(data)
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": "#111827",
            "borderColor": "#2D3B52",
            "textStyle": {"color": "#E6EDF5"},
        },
        "legend": {"top": 2, "type": "scroll", "textStyle": {"color": "#94A3B8", "fontSize": 11}},
        "grid": {"left": 66, "right": 20, "top": 34, "bottom": 32},
        "xAxis": {
            "type": "category",
            "axisLabel": {"hideOverlap": True, "color": "#94A3B8", "fontSize": 10},
        },
        "yAxis": {
            "scale": True,
            "splitLine": {"lineStyle": {"color": "#1E293B"}},
            "axisLabel": {"color": "#94A3B8"},
        },
        "dataZoom": [{"type": "inside"}],
        "dataset": {"source": df},
        "series": [
            {
                "name": name,
                "type": "line",
                "encode": {"x": "step", "y": name},
                "showSymbol": False,
                "lineStyle": {"width": 2},
            }
            for name in valid
        ],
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
                for k in (
                    "symbol",
                    "event_type",
                    "category",
                    "detail",
                    "message",
                    "order_id",
                    "source",
                    "verdict",
                )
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
