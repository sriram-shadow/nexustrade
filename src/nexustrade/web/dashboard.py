"""NexusTrade 2.0 — Trading Workstation Shell.

Unified dark-themed Streamlit workstation organizing all existing FastAPI
capabilities into nine clean primary workspaces:

1. Trading Dashboard — portfolio, equity, daily P&L, watchlist, chart, health
2. Market Terminal — interactive candlestick + volume + overlays + oscillators
3. Opportunity Scanner — ranked closed-candle setups & rejection audit
4. AI Committee — advisory 4-agent review, vote chart, reasoning traces
5. Strategy Lab — backtesting, multi-strategy comparison, robustness/OOS/WF, configs
6. Trade Setup — validated Entry/SL/TP chart levels & manual-approval handoff
7. Paper Trading — authoritative SQLite ledger, approvals, orders, fills, CSV
8. Performance & Risk — equity/drawdown, daily P&L, exposure, risk veto, kill switch
9. System Health — backend/runtime/provider/LLM/broker status, audit, config

All pages read live data from the FastAPI backend; nothing is hardcoded or fabricated.
Paper trading only, mandatory explicit manual approval, no automatic runtime start.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import datetime
from typing import Any

import httpx
import streamlit as st

from nexustrade.web.command_center_view import render_command_center_ws
from nexustrade.web.trading_helpers import classify_system_state, format_optional_metric
from nexustrade.web.workstation_views import (
    render_ai_committee_ws,
    render_market_terminal,
    render_opportunity_scanner_ws,
    render_paper_trading_ws,
    render_performance_risk_ws,
    render_strategy_lab_ws,
    render_system_health_ws,
    render_trade_setup_ws,
    render_trading_dashboard,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_URL = os.environ.get("NEXUSTRADE_API_URL", "http://localhost:8085")
DEMO_MODE = os.environ.get("NEXUSTRADE_DEMO_MODE", "").lower() in {"1", "true", "yes"}
DEFAULT_CONFIG_PATH = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")
REFRESH_OPTIONS = {"Off": 0, "15s": 15, "30s": 30, "60s": 60, "120s": 120}

st.set_page_config(
    page_title="NexusTrade 2.0 — Trading Workstation",
    page_icon=":material/candlestick_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _auth_headers() -> dict[str, str]:
    token = os.environ.get("NEXUSTRADE_API_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _api_get(path: str, **params: Any) -> Any:
    """GET helper that surfaces errors instead of silently returning None."""
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{API_URL}{path}", params=params, headers=_auth_headers())
            if resp.status_code >= 400:
                return {"_error": f"{resp.status_code} {resp.text[:200]}"}
            return resp.json()
    except httpx.HTTPError as exc:
        return {"_error": f"backend unreachable at {API_URL}: {exc}"}


def _api_post(
    path: str,
    payload: Any | None = None,
    params: Any | None = None,
    timeout: float = 60.0,
) -> Any:
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                f"{API_URL}{path}", json=payload, params=params, headers=_auth_headers()
            )
            if resp.status_code >= 400:
                return {"_error": f"{resp.status_code} {resp.text[:240]}"}
            return resp.json()
    except httpx.HTTPError as exc:
        return {"_error": f"backend unreachable at {API_URL}: {exc}"}


def _api_put(path: str, payload: Any) -> Any:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.put(f"{API_URL}{path}", json=payload, headers=_auth_headers())
            if resp.status_code >= 400:
                return {"_error": f"{resp.status_code} {resp.text[:240]}"}
            return resp.json()
    except httpx.HTTPError as exc:
        return {"_error": f"backend unreachable at {API_URL}: {exc}"}


def _api_delete(path: str) -> Any:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.delete(f"{API_URL}{path}", headers=_auth_headers())
            if resp.status_code >= 400:
                return {"_error": f"{resp.status_code} {resp.text[:240]}"}
            return resp.json()
    except httpx.HTTPError as exc:
        return {"_error": f"backend unreachable at {API_URL}: {exc}"}


def _show_error(payload: Any) -> bool:
    """Return True when an error was rendered (so callers can short-circuit)."""
    if isinstance(payload, dict) and "_error" in payload:
        st.error(payload["_error"])
        return True
    return False


# ---------------------------------------------------------------------------
# Backward-compatible formatting helpers (verified by unit tests)
# ---------------------------------------------------------------------------


_DIRECTION_EMOJI = {
    "strong_buy": "▲▲",
    "buy": "▲",
    "hold": "•",
    "sell": "▼",
    "strong_sell": "▼▼",
}


def _fmt_money(x: float | None, currency: str = "$") -> str:
    if x is None:
        return "—"
    sign = "-" if x < 0 else ""
    return f"{sign}{currency}{abs(x):,.2f}"


def _ts_short(ts: str | None) -> str:
    if not ts:
        return "—"
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).strftime("%H:%M:%S")
    except Exception:
        return ts


def _fmt_metric(value: Any, suffix: str = "", decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{decimals}f}{suffix}"


def _format_backtest_summary_cards(metrics: dict[str, Any]) -> list[tuple[str, str]]:
    """Build canonical metric summary cards from serialized BacktestMetrics."""
    return [
        ("Return", _fmt_metric(metrics.get("total_return_pct"), "%")),
        ("Annualized", _fmt_metric(metrics.get("annualized_return_pct"), "%")),
        ("Sharpe", _fmt_metric(metrics.get("sharpe_ratio"))),
        ("Sortino", _fmt_metric(metrics.get("sortino_ratio"))),
        ("Calmar", _fmt_metric(metrics.get("calmar_ratio"))),
        ("Max DD", _fmt_metric(metrics.get("max_drawdown_pct"), "%")),
        (
            "Expectancy",
            _fmt_money(metrics.get("expectancy"))
            if metrics.get("expectancy") is not None
            else "N/A",
        ),
        ("Profit Factor", _fmt_metric(metrics.get("profit_factor"))),
        ("Win rate", _fmt_metric(metrics.get("win_rate_pct"), "%", 1)),
        ("Trades", str(metrics.get("total_trades", metrics.get("num_trades", 0)))),
        ("Freq / yr", _fmt_metric(metrics.get("trade_frequency_per_year"), "", 1)),
        ("Excess vs B&H", _fmt_metric(metrics.get("excess_return_pct"), "%")),
    ]


# ---------------------------------------------------------------------------
# Navigation registry — 9 primary workspaces
# ---------------------------------------------------------------------------


def _navigate_to(workspace_name: str) -> None:
    if workspace_name in WORKSPACES:
        st.session_state["ws_active_page"] = workspace_name
        st.rerun()


def _ws_dashboard() -> None:
    render_trading_dashboard(_api_get, _api_post, navigate_to=_navigate_to)


def _ws_market_terminal() -> None:
    render_market_terminal(_api_get, _api_post, navigate_to=_navigate_to)


def _ws_scanner() -> None:
    render_opportunity_scanner_ws(_api_get, _api_post, navigate_to=_navigate_to)


def _ws_ai_committee() -> None:
    render_ai_committee_ws(_api_get, _api_post, navigate_to=_navigate_to)


def _ws_strategy_lab() -> None:
    render_strategy_lab_ws(_api_get, _api_post, _api_delete)


def _ws_trade_setup() -> None:
    render_trade_setup_ws(_api_get, _api_post, navigate_to=_navigate_to)


def _ws_paper_trading() -> None:
    render_paper_trading_ws(_api_get, _api_post)


def _ws_performance_risk() -> None:
    render_performance_risk_ws(_api_get, _api_post)


def _ws_system_health() -> None:
    render_system_health_ws(_api_get, _api_post, _api_put)


def _ws_command_center() -> None:
    render_command_center_ws(_api_get, _api_post, navigate_to=_navigate_to)


WORKSPACES: dict[str, tuple[str, str, Callable[[], None]]] = {
    "Trading Dashboard": (
        ":material/dashboard:",
        "Portfolio, markets, opportunities & status",
        _ws_dashboard,
    ),
    "AI Command Center": (
        ":material/smart_toy:",
        "Operational Copilot, tools, confirmations & audit",
        _ws_command_center,
    ),
    "Market Terminal": (
        ":material/candlestick_chart:",
        "Interactive candlestick charts & indicators",
        _ws_market_terminal,
    ),
    "Opportunity Scanner": (
        ":material/radar:",
        "Closed-candle strategy screening & ranking",
        _ws_scanner,
    ),
    "AI Committee": (
        ":material/groups:",
        "Advisory 4-agent verdicts & reasoning traces",
        _ws_ai_committee,
    ),
    "Strategy Lab": (
        ":material/science:",
        "Backtesting, comparisons, OOS & walk-forward",
        _ws_strategy_lab,
    ),
    "Trade Setup": (
        ":material/fact_check:",
        "Entry, stop-loss, targets & risk preview",
        _ws_trade_setup,
    ),
    "Paper Trading": (
        ":material/receipt_long:",
        "Approvals, orders, positions & ledger",
        _ws_paper_trading,
    ),
    "Performance & Risk": (
        ":material/analytics:",
        "Equity, drawdown, exposure & kill switch",
        _ws_performance_risk,
    ),
    "System Health": (
        ":material/health_and_safety:",
        "Backend, runtime, providers, audit & config",
        _ws_system_health,
    ),
}

# Backward-compatible alias dictionary referenced by existing unit tests.
PAGES: dict[str, Callable[[], None]] = {
    "Trading Dashboard": _ws_dashboard,
    "Market Overview": _ws_market_terminal,
    "Opportunity Scanner": _ws_scanner,
    "Strategy Lab": _ws_strategy_lab,
    "AI Committee": _ws_ai_committee,
    "Trade Setup": _ws_trade_setup,
    "Paper Trading": _ws_paper_trading,
    "Performance & Risk": _ws_performance_risk,
    "Audit & System Status": _ws_system_health,
    "Live Monitor": _ws_dashboard,
    "Portfolio": _ws_dashboard,
    "Agents & Reasoning": _ws_ai_committee,
    "Orders & Trades": _ws_paper_trading,
    "Backtest": _ws_strategy_lab,
    "Risk & Kill Switch": _ws_performance_risk,
    "Configuration": _ws_system_health,
    "Audit Log": _ws_system_health,
    "Health": _ws_system_health,
    "AI Command Center": _ws_command_center,
}


# ---------------------------------------------------------------------------
# Sidebar & Top Status Bar
# ---------------------------------------------------------------------------


def _byo_key_panel() -> None:
    """Bring-your-own-LLM-key panel for optional hosted demo mode."""
    with st.sidebar.expander("Bring your own LLM key", icon=":material/key:", expanded=False):
        provider = st.selectbox(
            "Provider", ["anthropic", "openai", "groq", "openrouter"], index=2
        )
        key = st.text_input("API key", type="password")
        cols = st.columns(2)
        if cols[0].button("Save", width="stretch", type="primary"):
            env_key = {
                "anthropic": "ANTHROPIC_API_KEY",
                "openai": "OPENAI_API_KEY",
                "groq": "GROQ_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
            }[provider]
            if not key:
                st.warning("Enter a key first.")
            else:
                os.environ[env_key] = key
                st.success(f"{env_key} stored for this session.")
        if cols[1].button("Clear", width="stretch"):
            for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
                os.environ.pop(k, None)
            st.success("Cleared session keys.")


def _sidebar(health: Any, snap: Any) -> tuple[str, int]:
    """Compact workstation navigation sidebar with manual runtime controls."""
    with st.sidebar:
        st.markdown("## :material/candlestick_chart: NexusTrade")
        st.caption("Trading workstation · v2.0")

        state_label, state_color, _ = classify_system_state(health, snap)
        st.markdown(f":{state_color}-badge[{state_label}]  :gray-badge[PAPER ONLY]")
        if isinstance(snap, dict) and "_error" not in snap and snap.get("last_tick_at"):
            st.caption(f"Last tick: `{_ts_short(snap.get('last_tick_at'))}`")

        workspace_names = list(WORKSPACES.keys())
        current = st.session_state.get("ws_active_page", workspace_names[0])
        if current not in WORKSPACES:
            current = workspace_names[0]

        page = st.radio(
            "Workspace",
            options=workspace_names,
            index=workspace_names.index(current),
            format_func=lambda name: f"{WORKSPACES[name][0]}  {name}",
            key="ws_active_page",
            label_visibility="collapsed",
        )

        st.markdown("##### :material/power_settings_new: Runtime control")
        rc1, rc2 = st.columns(2)
        if rc1.button("Start", width="stretch", type="primary", key="sb_rt_start"):
            with st.spinner("Starting…"):
                r = _api_post("/runtime/start", {"config_path": DEFAULT_CONFIG_PATH})
                if not _show_error(r):
                    st.toast("Paper runtime started.")
                    st.rerun()
        if rc2.button("Stop", width="stretch", key="sb_rt_stop"):
            r = _api_post("/runtime/stop")
            if not _show_error(r):
                st.toast("Paper runtime stopped.")
                st.rerun()
        rc3, rc4 = st.columns(2)
        if rc3.button("Init only", width="stretch", key="sb_rt_init"):
            r = _api_post("/runtime/initialize", {"config_path": DEFAULT_CONFIG_PATH})
            if not _show_error(r):
                st.toast("Runtime initialized (scheduler stopped).")
                st.rerun()
        if rc4.button("1 tick", width="stretch", key="sb_rt_tick"):
            with st.spinner("Running tick…"):
                r = _api_post("/runtime/tick", {"config_path": DEFAULT_CONFIG_PATH})
                if not _show_error(r):
                    st.toast(
                        f"Tick: {r.get('signals_emitted', 0)} signals, "
                        f"{r.get('orders_placed', 0)} placed, "
                        f"{r.get('orders_blocked', 0)} blocked"
                    )
                    st.rerun()

        refresh_label = st.selectbox(
            "Auto-refresh", list(REFRESH_OPTIONS), index=0, key="sb_refresh"
        )
        refresh_secs = REFRESH_OPTIONS[refresh_label]

        if DEMO_MODE:
            _byo_key_panel()

        st.caption(f"API: `{API_URL}`")
    return page, refresh_secs


def _top_bar(page: str, health: Any, snap: Any, port: Any) -> None:
    """Compact workstation header showing workspace title, status badges, and equity."""
    icon, subtitle, _ = WORKSPACES[page]
    state_label, state_color, _ = classify_system_state(health, snap)
    backend_ok = isinstance(health, dict) and "_error" not in health
    equity_txt = (
        format_optional_metric(port.get("total_value"), kind="money")
        if isinstance(port, dict) and "_error" not in port
        else "Unavailable"
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns([2.6, 2.2, 0.7], vertical_alignment="center")
        with c1:
            st.markdown(f"### {icon} {page}")
            st.caption(subtitle)
        with c2:
            b_badge = ":green-badge[API OK]" if backend_ok else ":red-badge[API DOWN]"
            st.markdown(
                f"{b_badge}  :{state_color}-badge[{state_label}]  "
                f":gray-badge[PAPER ONLY]  :blue-badge[EQ {equity_txt}]",
                text_alignment="right",
            )
        with c3:
            if st.button(
                ":material/refresh:", key="top_refresh", help="Refresh workspace", width="stretch"
            ):
                st.rerun()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    health = _api_get("/health")
    snap = _api_get("/runtime")
    port = _api_get("/paper-trading/portfolio")
    page, refresh = _sidebar(health, snap)
    _top_bar(page, health, snap, port)

    render_fn = WORKSPACES[page][2]
    if refresh > 0 and hasattr(st, "fragment"):
        @st.fragment(run_every=f"{refresh}s")
        def _auto_view() -> None:
            render_fn()

        _auto_view()
    else:
        render_fn()


if __name__ == "__main__":
    main()
