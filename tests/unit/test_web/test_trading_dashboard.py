"""Unit tests for Phase 13 Trading Dashboard helpers, views, and safety guarantees."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.web.trading_helpers import (
    build_candlestick_option,
    build_paper_order_payload,
    classify_quote_freshness,
    compute_equity_and_drawdown,
    compute_indicator_frame,
    extract_configured_watchlist,
    filter_audit_records,
    format_optional_metric,
    parse_bars_to_ohlcv,
)


def _sample_bars(count: int = 35, symbol: str = "AAPL") -> list[OHLCV]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    bars: list[OHLCV] = []
    px = 100.0
    for i in range(count):
        px += 0.5 if i % 3 else -0.2
        bars.append(
            OHLCV(
                timestamp=start + timedelta(hours=i),
                open=round(px - 0.3, 4),
                high=round(px + 0.8, 4),
                low=round(px - 0.7, 4),
                close=round(px, 4),
                volume=1000.0 + i * 25.0,
                symbol=symbol,
                timeframe="1h",
                source="yahoo",
            )
        )
    return bars


# ----------------------------------------------------------------------
# Helper correctness & no-fabricated-zero guarantees
# ----------------------------------------------------------------------


def test_classify_quote_freshness_levels() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    assert classify_quote_freshness(None, now=now) == ("unavailable", None)
    assert classify_quote_freshness({"_error": "502 down"}, now=now) == ("unavailable", None)
    assert classify_quote_freshness({"last": float("nan")}, now=now) == ("unavailable", None)
    assert classify_quote_freshness(
        {"last": 100.0, "timestamp": (now - timedelta(seconds=30)).isoformat()}, now=now
    ) == ("live", 30.0)
    assert classify_quote_freshness(
        {"last": 100.0, "timestamp": (now - timedelta(seconds=300)).isoformat()}, now=now
    ) == ("delayed", 300.0)
    assert classify_quote_freshness(
        {"last": 100.0, "timestamp": (now - timedelta(hours=2)).isoformat()}, now=now
    ) == ("stale", 7200.0)
    assert classify_quote_freshness(
        {"last": 100.0, "timestamp": (now - timedelta(days=3)).isoformat()}, now=now
    )[0] == "historical"


def test_classify_quote_freshness_respects_stale_closed_and_future_metadata() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    # Explicit closed-market stale flag must NEVER be classified as live or delayed.
    assert classify_quote_freshness(
        {
            "last": 342.5,
            "age_seconds": 15.0,
            "is_stale": True,
            "data_freshness": "last_known_closed",
            "market_status": "closed",
        },
        now=now,
    ) == ("last_known_closed", 15.0)
    assert classify_quote_freshness(
        {
            "last": 342.5,
            "timestamp": (now - timedelta(days=2)).isoformat(),
            "is_stale": True,
            "data_freshness": "last_known_closed",
            "market_status": "closed",
        },
        now=now,
    )[0] == "last_known_closed"
    # Generic is_stale=True with small age_seconds must never report live.
    assert classify_quote_freshness(
        {"last": 100.0, "age_seconds": 10.0, "is_stale": True}, now=now
    ) == ("stale", 10.0)
    # Future timestamps and negative/NaN ages must fail closed to unavailable.
    assert classify_quote_freshness(
        {"last": 100.0, "timestamp": (now + timedelta(seconds=60)).isoformat()}, now=now
    ) == ("unavailable", None)
    assert classify_quote_freshness(
        {"last": 100.0, "age_seconds": -5.0}, now=now
    ) == ("unavailable", None)
    assert classify_quote_freshness(
        {"last": 100.0, "age_seconds": float("nan")}, now=now
    ) == ("unavailable", None)
    # Normal fresh open-market quote still reports live.
    assert classify_quote_freshness(
        {
            "last": 100.0,
            "age_seconds": 25.0,
            "is_stale": False,
            "data_freshness": "live_or_delayed",
            "market_status": "open",
        },
        now=now,
    ) == ("live", 25.0)
    # Closed market must NEVER be presented as live even when age_seconds is small.
    assert classify_quote_freshness(
        {
            "last": 100.0,
            "age_seconds": 15.0,
            "is_stale": False,
            "data_freshness": "live_or_delayed",
            "market_status": "closed",
        },
        now=now,
    ) == ("closed", 15.0)
    # Stale or future timestamp must override a small age_seconds value.
    assert classify_quote_freshness(
        {
            "last": 100.0,
            "age_seconds": 10.0,
            "timestamp": (now - timedelta(days=2)).isoformat(),
        },
        now=now,
    )[0] == "historical"
    assert classify_quote_freshness(
        {
            "last": 100.0,
            "age_seconds": 10.0,
            "timestamp": (now + timedelta(seconds=60)).isoformat(),
        },
        now=now,
    ) == ("unavailable", None)


def test_format_optional_metric_never_turns_missing_into_zero() -> None:
    assert format_optional_metric(None) == "Unavailable"
    assert format_optional_metric(float("nan"), kind="percent") == "Unavailable"
    assert format_optional_metric(float("inf"), kind="money") == "Unavailable"
    assert format_optional_metric(True, kind="int") == "Unavailable"
    assert format_optional_metric(0.0, kind="money") == "$0.00"
    assert format_optional_metric(-42.5, kind="money") == "-$42.50"
    assert format_optional_metric(62.356, kind="percent") == "62.36%"


def test_extract_configured_watchlist_multi_market_and_disabled() -> None:
    cfg = {
        "config": {
            "markets": {
                "india_equity": {"enabled": True, "symbols": ["RELIANCE.NS", "TCS.NS"]},
                "us_equity": {"enabled": True, "symbols": ["AAPL"]},
                "forex": {"enabled": True, "symbols": ["EURUSD=X"]},
                "precious_metals": {"enabled": True, "symbols": ["XAUUSD=X"]},
                "crypto": {"enabled": False, "symbols": ["BTC-USD"]},
            }
        }
    }
    wl = extract_configured_watchlist(cfg)
    symbols = {row["symbol"] for row in wl}
    assert symbols == {"RELIANCE.NS", "TCS.NS", "AAPL", "EURUSD=X", "XAUUSD=X"}
    assert "BTC-USD" not in symbols
    assert extract_configured_watchlist({"_error": "offline"}) == []


def test_parse_bars_filters_invalid_and_sorts() -> None:
    raw = [
        {
            "timestamp": "2026-01-02T00:00:00+00:00",
            "open": 102,
            "high": 104,
            "low": 101,
            "close": 103,
            "volume": 500,
            "source": "yahoo",
        },
        {"timestamp": "2026-01-01T00:00:00+00:00", "open": -1, "high": 1, "low": -2, "close": 0},
        {
            "timestamp": "2026-01-01T00:00:00+00:00",
            "open": 100,
            "high": 102,
            "low": 99,
            "close": 101,
            "volume": 400,
            "source": "yahoo",
        },
    ]
    bars = parse_bars_to_ohlcv(raw, symbol="AAPL", timeframe="1d")
    assert len(bars) == 2
    assert bars[0].close == 101.0
    assert bars[1].close == 103.0


def test_indicator_frame_and_echarts_candlestick_option() -> None:
    bars = _sample_bars(35)
    df = compute_indicator_frame(
        bars,
        overlays=["SMA 20", "EMA 21", "Bollinger Bands"],
        oscillators=["RSI 14", "MACD"],
    )
    assert len(df) == 35
    assert "sma_20" in df.columns
    assert "ema_21" in df.columns
    assert "bb_upper" in df.columns
    assert "rsi_14" in df.columns
    # Warm-up bars must remain NaN, never misleading zero!
    assert df["sma_20"].isna().iloc[0]
    assert df["rsi_14"].isna().iloc[0]

    opt = build_candlestick_option(
        df, symbol="AAPL", timeframe="1h", overlays=["SMA 20", "Bollinger Bands"]
    )
    assert opt["dataset"]["source"] is df
    assert any(s["type"] == "candlestick" for s in opt["series"])
    assert any(s["name"] == "SMA 20" for s in opt["series"])
    assert any(s["name"] == "BB Upper" for s in opt["series"])
    assert len(opt["dataZoom"]) == 2


def test_compute_equity_and_drawdown() -> None:
    assert compute_equity_and_drawdown([]).empty
    assert compute_equity_and_drawdown({"_error": "down"}).empty
    pts = [
        {"timestamp": "2026-01-01T00:00:00Z", "total_value": 100_000.0},
        {"timestamp": "2026-01-02T00:00:00Z", "total_value": 110_000.0},
        {"timestamp": "2026-01-03T00:00:00Z", "total_value": 99_000.0},
    ]
    df = compute_equity_and_drawdown(pts)
    assert df["peak"].tolist() == [100_000.0, 110_000.0, 110_000.0]
    assert df["drawdown_pct"].iloc[-1] == pytest.approx(-10.0)


def test_filter_audit_records() -> None:
    records = [
        {"source": "paper_trading", "level": "info", "symbol": "AAPL", "event_type": "order_filled", "detail": "Filled"},
        {"source": "risk_engine", "level": "warn", "symbol": "MSFT", "event_type": "risk_rejected", "detail": "Exposure cap"},
        {"source": "runtime", "level": "error", "symbol": "RELIANCE.NS", "event_type": "provider", "detail": "Timeout"},
    ]
    assert len(filter_audit_records(records, query="msft")) == 1
    assert len(filter_audit_records(records, level="error")) == 1
    assert len(filter_audit_records(records, source="paper_trading")) == 1
    assert filter_audit_records(records, query="nonexistent") == []


def test_build_paper_order_payload_validation() -> None:
    p, err = build_paper_order_payload(
        symbol="AAPL",
        side="buy",
        order_type="market",
        market="us_equity",
        quantity=10,
        reference_price=100,
        limit_price=None,
        stop_price=None,
        stop_loss=None,
        take_profit=None,
    )
    assert p is None and err is not None and "stop-loss" in err.lower()

    p_fno, err_fno = build_paper_order_payload(
        symbol="NIFTY",
        side="buy",
        order_type="market",
        market="india_fno",
        quantity=50,
        reference_price=22000,
        limit_price=None,
        stop_price=None,
        stop_loss=21900,
        take_profit=None,
        is_fno=False,
    )
    assert p_fno is None and err_fno is not None and "india_fno" in err_fno

    p_ok, err_ok = build_paper_order_payload(
        symbol="aapl",
        side="buy",
        order_type="limit",
        market="us_equity",
        quantity=10,
        reference_price=None,
        limit_price=99.0,
        stop_price=None,
        stop_loss=95.0,
        take_profit=108.0,
    )
    assert err_ok is None and p_ok is not None
    assert p_ok["symbol"] == "AAPL"
    assert p_ok["limit_price"] == 99.0
    assert p_ok["stop_loss"] == 95.0


# ----------------------------------------------------------------------
# Dashboard registration & headless safety verification
# ----------------------------------------------------------------------


def test_dashboard_registers_all_phase13_and_legacy_pages() -> None:
    from nexustrade.web.dashboard import PAGES

    for expected in (
        "Market Overview",
        "Opportunity Scanner",
        "AI Committee",
        "Trade Setup",
        "Paper Trading",
        "Performance & Risk",
        "Audit & System Status",
        "Live Monitor",
        "Portfolio",
        "Agents",
        "Backtest",
        "Risk",
        "Configuration",
        "Audit Log",
    ):
        assert any(expected in k for k in PAGES), f"Missing page: {expected}"


def test_paper_trading_view_never_sends_caller_supplied_quotes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the Paper Trading view posts empty approve body & symbol-only process-quote."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import nexustrade.web.trading_views as tv

    posts: list[tuple[str, Any]] = []
    clicked_keys: set[str] = {"p13_apr_po_test_1", "p13_proc_btn"}

    class _FakeCol:
        def markdown(self, *args: Any, **kwargs: Any) -> None:
            return None

        def caption(self, *args: Any, **kwargs: Any) -> None:
            return None

        def button(self, *args: Any, key: str | None = None, **kwargs: Any) -> bool:
            return key in clicked_keys

        def text_input(self, *args: Any, value: str = "", **kwargs: Any) -> str:
            return value

        def segmented_control(self, *args: Any, default: str = "buy", **kwargs: Any) -> str:
            return default

        def selectbox(self, *args: Any, **kwargs: Any) -> str:
            opts = kwargs.get("options") or (args[1] if len(args) > 1 else ["market"])
            return str(opts[0])

        def number_input(self, *args: Any, value: float = 0.0, **kwargs: Any) -> float:
            return float(value)

    fake_st = MagicMock()
    fake_st.container.side_effect = lambda *a, **kw: nullcontext()
    fake_st.expander.side_effect = lambda *a, **kw: nullcontext()
    fake_st.form.side_effect = lambda *a, **kw: nullcontext()
    fake_st.columns.side_effect = lambda n, **kw: [_FakeCol() for _ in range(n if isinstance(n, int) else len(n))]
    fake_st.text_input.return_value = "AAPL"
    fake_st.segmented_control.return_value = "Orders"
    fake_st.number_input.return_value = 0.0
    fake_st.selectbox.return_value = "market"
    fake_st.form_submit_button.return_value = False
    fake_st.button.side_effect = lambda *a, key=None, **kw: key in clicked_keys

    monkeypatch.setattr(tv, "st", fake_st)

    def _fake_get(path: str, **params: Any) -> Any:
        if path == "/paper-trading/portfolio":
            return {"cash": 90000.0, "total_value": 100000.0, "daily_pnl": 0.0, "positions": [], "circuit_breaker_active": False}
        if path == "/paper-trading/performance":
            return {"realized_pnl": 0.0, "unrealized_pnl": 0.0}
        if path == "/paper-trading/orders" and params.get("status") == "pending_approval":
            return [
                {
                    "order_id": "po_test_1",
                    "symbol": "AAPL",
                    "side": "buy",
                    "order_type": "market",
                    "remaining_qty": 10.0,
                    "stop_loss": 95.0,
                    "plan_id": None,
                    "risk_decision_id": "dec_1",
                    "reapproval_required": False,
                }
            ]
        return []

    def _fake_post(path: str, payload: Any | None = None, params: Any | None = None) -> Any:
        posts.append((path, payload))
        if "/approve" in path:
            return {"order": {"status": "filled"}}
        if path == "/paper-trading/process-quote":
            return {"symbol": "AAPL", "source": "yahoo", "executions": []}
        return {"reconciled": True, "equity_discrepancy": 0.0}

    tv.render_paper_trading(_fake_get, _fake_post)

    assert ("/paper-trading/orders/po_test_1/approve", {}) in posts
    assert ("/paper-trading/process-quote", {"symbol": "AAPL"}) in posts


def test_all_phase13_views_handle_backend_offline_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every Phase 13 view must render gracefully without raising when API is unreachable."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import nexustrade.web.trading_views as tv

    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.container.side_effect = lambda *a, **kw: nullcontext()
    fake_st.expander.side_effect = lambda *a, **kw: MagicMock(open=False)
    fake_st.form.side_effect = lambda *a, **kw: nullcontext()
    fake_st.columns.side_effect = lambda n, **kw: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
    fake_st.multiselect.return_value = []
    fake_st.button.return_value = False
    fake_st.form_submit_button.return_value = False
    monkeypatch.setattr(tv, "st", fake_st)

    def _offline(*args: Any, **kwargs: Any) -> dict[str, str]:
        return {"_error": "backend unreachable"}

    for fn in (
        tv.render_market_overview,
        tv.render_opportunity_scanner,
        tv.render_ai_committee,
        tv.render_trade_setup,
        tv.render_paper_trading,
        tv.render_performance_and_risk,
        tv.render_audit_and_status,
    ):
        fn(_offline, _offline)


def test_market_overview_warns_on_last_known_closed_quote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Market Overview must visibly flag closed-market stale quotes and warn."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import nexustrade.web.trading_views as tv

    df_frames: list[Any] = []
    warnings: list[tuple[str, str | None]] = []

    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.container.side_effect = lambda *a, **kw: nullcontext()
    fake_st.columns.side_effect = lambda n, **kw: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    fake_st.pills.return_value = []
    fake_st.number_input.return_value = 5
    fake_st.button.return_value = True
    fake_st.dataframe.side_effect = lambda df, *a, **kw: df_frames.append(df)
    fake_st.warning.side_effect = lambda msg, *a, **kw: warnings.append(
        (str(msg), kw.get("title"))
    )
    monkeypatch.setattr(tv, "st", fake_st)

    def _fake_get(path: str, **params: Any) -> Any:
        if path == "/config":
            return {"markets": {"us_equity": {"enabled": True, "symbols": ["AAPL"]}}}
        if path == "/markets/AAPL/quote":
            return {
                "symbol": "AAPL",
                "bid": 342.0,
                "ask": 343.0,
                "last": 342.5,
                "volume": 1000.0,
                "source": "yahoo",
                "timestamp": "2026-12-25T21:00:00+00:00",
                "age_seconds": 15.0,
                "is_stale": True,
                "data_freshness": "last_known_closed",
                "market_status": "closed",
            }
        return {"_error": "not needed"}

    tv.render_market_overview(_fake_get, _fake_get)

    assert len(df_frames) == 1
    assert df_frames[0].iloc[0]["Status"] == "last_known_closed"
    assert any(title == "Stale or closed-market quotes" for _, title in warnings)


def test_workstation_watchlist_warns_on_standalone_closed_quote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workstation Active Watchlist must label standalone closed quotes stale and warn."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import nexustrade.web.workstation_views as wv

    df_frames: list[Any] = []
    warnings: list[tuple[str, str | None]] = []

    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.container.side_effect = lambda *a, **kw: nullcontext()
    fake_st.columns.side_effect = lambda n, **kw: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    fake_st.button.return_value = False
    fake_st.selectbox.return_value = "AAPL"
    fake_st.segmented_control.return_value = "1d"
    fake_st.dataframe.side_effect = lambda df, *a, **kw: df_frames.append(df)
    fake_st.warning.side_effect = lambda msg, *a, **kw: warnings.append(
        (str(msg), kw.get("title"))
    )
    monkeypatch.setattr(wv, "st", fake_st)

    def _fake_get(path: str, **params: Any) -> Any:
        if path == "/config":
            return {"markets": {"us_equity": {"enabled": True, "symbols": ["AAPL"]}}}
        if path == "/health/providers":
            return {"status": "not_started"}
        if path == "/markets/AAPL/quote" and params.get("standalone") == "true":
            return {
                "symbol": "AAPL",
                "bid": 342.0,
                "ask": 343.0,
                "last": 342.5,
                "volume": 1000.0,
                "source": "yahoo",
                "timestamp": "2026-12-25T21:00:00+00:00",
                "age_seconds": 15.0,
                "standalone": True,
                "is_stale": True,
                "data_freshness": "last_known_closed",
                "market_status": "closed",
            }
        if path == "/paper-trading/portfolio":
            return {"_error": "offline"}
        return {"_error": "offline"}

    wv.render_trading_dashboard(_fake_get, _fake_get)

    wl_df = next(df for df in df_frames if "As of (UTC)" in df.columns)
    assert wl_df.iloc[0]["Status"] == "last close (stale, RO)"
    assert wl_df.iloc[0]["Session"] == "closed"
    assert wl_df.iloc[0]["As of (UTC)"] == "2026-12-25 21:00:00"
    assert any(title == "Stale or closed-market quotes" for _, title in warnings)


def test_market_overview_hides_invalid_non_error_quote_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-error invalid quotes (negative/future) must render Unavailable, not bad prices."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import nexustrade.web.trading_views as tv

    df_frames: list[Any] = []
    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.container.side_effect = lambda *a, **kw: nullcontext()
    fake_st.columns.side_effect = lambda n, **kw: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    fake_st.pills.return_value = []
    fake_st.number_input.return_value = 5
    fake_st.button.return_value = True
    fake_st.dataframe.side_effect = lambda df, *a, **kw: df_frames.append(df)
    monkeypatch.setattr(tv, "st", fake_st)

    def _fake_get(path: str, **params: Any) -> Any:
        if path == "/config":
            return {"markets": {"us_equity": {"enabled": True, "symbols": ["AAPL"]}}}
        if path == "/markets/AAPL/quote":
            return {"symbol": "AAPL", "last": -1.0, "bid": -2.0, "ask": -1.0, "volume": 10}
        return {"_error": "not needed"}

    tv.render_market_overview(_fake_get, _fake_get)
    assert df_frames[0].iloc[0]["Last"] == "Unavailable"
    assert df_frames[0].iloc[0]["Bid"] == "—"
    assert df_frames[0].iloc[0]["Status"] == "unavailable"


def test_workstation_watchlist_converts_timestamp_offset_to_utc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active Watchlist 'As of (UTC)' must convert non-UTC offsets to UTC."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import nexustrade.web.workstation_views as wv

    df_frames: list[Any] = []
    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.container.side_effect = lambda *a, **kw: nullcontext()
    fake_st.columns.side_effect = lambda n, **kw: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    fake_st.button.return_value = False
    fake_st.selectbox.return_value = "RELIANCE.NS"
    fake_st.segmented_control.return_value = "1d"
    fake_st.dataframe.side_effect = lambda df, *a, **kw: df_frames.append(df)
    monkeypatch.setattr(wv, "st", fake_st)

    def _fake_get(path: str, **params: Any) -> Any:
        if path == "/config":
            return {"markets": {"india_equity": {"enabled": True, "symbols": ["RELIANCE.NS"]}}}
        if path == "/health/providers":
            return {"status": "not_started"}
        if path == "/markets/RELIANCE.NS/quote" and params.get("standalone") == "true":
            return {
                "symbol": "RELIANCE.NS",
                "last": 2500.0,
                "source": "yahoo",
                "timestamp": "2026-12-26T02:30:00+05:30",
                "age_seconds": 15.0,
                "standalone": True,
                "is_stale": False,
                "data_freshness": "live_or_delayed",
                "market_status": "closed",
            }
        return {"_error": "offline"}

    wv.render_trading_dashboard(_fake_get, _fake_get)
    wl_df = next(df for df in df_frames if "As of (UTC)" in df.columns)
    assert wl_df.iloc[0]["As of (UTC)"] == "2026-12-25 21:00:00"
    assert wl_df.iloc[0]["Status"] == "closed (RO)"
