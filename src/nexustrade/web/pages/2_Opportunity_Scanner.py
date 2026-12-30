"""Streamlit UI for configured multi-market opportunity scanning."""
from __future__ import annotations

import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st
import yaml

API_URL = os.environ.get("NEXUSTRADE_API_URL", "http://localhost:8085").rstrip("/")
CONFIG_PATH = Path(os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml"))


def _get(path: str, timeout: float = 10.0) -> dict:
    try:
        response = httpx.get(f"{API_URL}{path}", timeout=timeout)
        if response.status_code >= 400:
            return {"_error": f"{response.status_code}: {response.text[:700]}"}
        return response.json()
    except httpx.HTTPError as exc:
        return {"_error": f"Could not reach NexusTrade API at {API_URL}: {exc}"}


def _post(path: str, payload: dict, timeout: float = 300.0) -> dict:
    try:
        response = httpx.post(f"{API_URL}{path}", json=payload, timeout=timeout)
        if response.status_code >= 400:
            return {"_error": f"{response.status_code}: {response.text[:700]}"}
        return response.json()
    except httpx.HTTPError as exc:
        return {"_error": f"Could not reach NexusTrade API at {API_URL}: {exc}"}


def _watchlist() -> list[tuple[str, str]]:
    try:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
        markets = config.get("markets", {})
        return [
            (symbol, market)
            for market, settings in markets.items()
            for symbol in settings.get("symbols", [])
        ]
    except (OSError, yaml.YAMLError, AttributeError):
        return []


st.title("NexusTrade Opportunity Scanner")
st.caption("Configured markets → closed-candle screening → four-model AI committee")
st.warning(
    "Research and paper mode only. The scanner does not start the trading loop, "
    "call the risk engine, create orders, or execute trades."
)

watchlist = _watchlist()
if not watchlist:
    st.error(f"No configured symbols found in {CONFIG_PATH}.")
    st.stop()

with st.expander("Runtime setup", expanded=False):
    st.write(
        "Initialize the paper runtime to load configured market-data providers "
        "and the four independently routed AI analysts. This does not start the loop."
    )
    if st.button("Initialize paper runtime", type="secondary"):
        with st.spinner("Initializing paper-only runtime..."):
            initialized = _post(
                "/runtime/initialize",
                {"config_path": str(CONFIG_PATH)},
                timeout=60,
            )
        if "_error" in initialized:
            st.error(initialized["_error"])
        else:
            st.success(
                f"Runtime: {initialized.get('status')} · "
                f"loop running: {initialized.get('loop_running', False)}"
            )

market_names = sorted({market for _, market in watchlist})
selected_markets = st.multiselect(
    "Markets",
    options=market_names,
    default=market_names,
)
available_symbols = [
    symbol for symbol, market in watchlist if market in selected_markets
]
selected_symbols = st.multiselect(
    "Symbols to scan (empty selection means select all displayed symbols)",
    options=available_symbols,
    default=available_symbols,
)
timeframes = st.multiselect(
    "Chart timeframes",
    options=["15m", "1h", "4h"],
    default=["15m", "1h", "4h"],
)
max_candidates = st.slider(
    "Maximum candidates sent to the AI committee",
    min_value=1,
    max_value=3,
    value=2,
    help=(
        "The heuristic scanner checks every selected symbol; only the top candidates use AI tokens."
    ),
)

st.subheader("Background live monitor")
st.caption(
    "This scanner runs independently of the trading loop. It repeats market-data "
    "screening and AI review at the chosen interval; it never places orders."
)
monitor_interval = st.select_slider(
    "Scan interval",
    options=[300, 600, 900, 1800, 3600],
    value=900,
    format_func=lambda seconds: f"{seconds // 60} minutes",
)
monitor_max_candidates = st.slider(
    "Monitor candidates sent to the AI committee per cycle",
    min_value=1,
    max_value=3,
    value=1,
)
monitor_cols = st.columns(3)
if monitor_cols[0].button(
    "Start background monitor",
    use_container_width=True,
    disabled=not selected_markets or not timeframes,
):
    monitor_result = _post(
        "/opportunities/monitor/start",
        {
            "symbols": selected_symbols or available_symbols,
            "timeframes": timeframes,
            "interval_seconds": monitor_interval,
            "max_candidates": monitor_max_candidates,
        },
        timeout=20,
    )
    if "_error" in monitor_result:
        st.error(monitor_result["_error"])
    else:
        st.session_state["opportunity_monitor_status"] = monitor_result
        if monitor_result.get("started"):
            st.success("Background opportunity monitor started.")
        else:
            st.info("The background monitor is already running.")
if monitor_cols[1].button("Stop background monitor", use_container_width=True):
    monitor_result = _post("/opportunities/monitor/stop", {}, timeout=20)
    if "_error" in monitor_result:
        st.error(monitor_result["_error"])
    else:
        st.session_state["opportunity_monitor_status"] = monitor_result
        st.info((
            "Background monitor stopped."
        ) if monitor_result.get("stopped") else "Monitor was not running.")
if monitor_cols[2].button("Refresh monitor status", use_container_width=True):
    st.session_state["opportunity_monitor_status"] = _get("/opportunities/monitor/status")

monitor_status = st.session_state.get("opportunity_monitor_status")
if monitor_status is None:
    monitor_status = _get("/opportunities/monitor/status")
    st.session_state["opportunity_monitor_status"] = monitor_status
if "_error" not in monitor_status:
    status_cols = st.columns(3)
    status_cols[0].metric("Monitor", "Running" if monitor_status.get("active") else "Stopped")
    status_cols[1].metric("Completed scans", monitor_status.get("scan_count", 0))
    status_cols[2].metric("Interval", f"{monitor_status.get('interval_seconds', 0) // 60} min")
    st.caption(f"Last scan started: {monitor_status.get('last_scan_at') or 'Not yet scanned'}")
    if monitor_status.get("last_error"):
        st.warning(monitor_status["last_error"])
    if monitor_status.get("last_result"):
        st.session_state["watchlist_opportunity_result"] = monitor_status["last_result"]
else:
    st.caption("Initialize the runtime to view monitor status.")

st.divider()

if st.button(
    "Scan configured markets",
    type="primary",
    use_container_width=True,
    disabled=not selected_markets or not timeframes,
):
    payload = {
        "symbols": selected_symbols or available_symbols,
        "timeframes": timeframes,
        "max_candidates": max_candidates,
    }
    with st.spinner(
        f"Screening {len(selected_symbols or available_symbols)} symbols "
        f"across {len(timeframes)} timeframes; reviewing up to {max_candidates} candidates..."
    ):
        result = _post("/opportunities/scan-watchlist", payload)
    if "_error" in result:
        st.error(result["_error"])
    else:
        st.session_state["watchlist_opportunity_result"] = result

cached_result = st.session_state.get("watchlist_opportunity_result")
result = cached_result if isinstance(cached_result, dict) else {}
if result:
    st.divider()
    cols = st.columns(3)
    cols[0].metric("Symbols scanned", result.get("symbols_scanned", 0))
    cols[1].metric("Heuristic candidates", result.get("candidate_count", 0))
    reviewed = sum(
        1 for item in result.get("results", [])
        if item.get("committee", {}).get("review_status") in {"accepted", "partial"}
    )
    cols[2].metric("AI committee reviews", reviewed)
    st.caption(f"Generated: {result.get('generated_at', '—')}")

    for item in result.get("results", []):
        with st.expander(
            f"{item.get('symbol')} · {item.get('market')} · "
            f"{item.get('status')} · screen rank {item.get('screen_score', 0)}/100",
            expanded=bool(item.get("committee")),
        ):
            st.write(
                "**Candidate timeframes:**",
                ", ".join(item.get("candidate_timeframes", [])) or "None",
            )
            for frame in item.get("timeframes", []):
                st.markdown(f"**{frame.get('timeframe')} — {frame.get('status')}**")
                if frame.get("error"):
                    st.warning(frame["error"])
                chart_data = frame.get("chart_data", [])
                if chart_data:
                    data = pd.DataFrame(chart_data)
                    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
                    data = data.set_index("timestamp")
                    st.line_chart(data[["close"]], height=130, use_container_width=True)
                if frame.get("reasons"):
                    for reason in frame["reasons"]:
                        st.write(f"- {reason}")

            committee = item.get("committee")
            if not committee:
                if item.get("committee_status"):
                    st.info(
                        "Candidate was not sent to the AI committee because of the candidate limit."
                    )
                continue

            st.divider()
            st.subheader("AI trading committee")
            status = committee.get("status", "unavailable")
            if status != "complete":
                st.warning(
                    f"Partial committee: {committee.get('ai_analyst_count', 0)}/"
                    f"{len(committee.get('expected_ai_analysts', []))} valid AI analysts. "
                    "This is not a four-model consensus."
                )
            else:
                st.success("All four configured AI analyst responses were valid.")
            summary = st.columns(4)
            summary[0].metric("Committee decision", committee.get("committee_decision", "NO_TRADE"))
            summary[1].metric((
                "Aggregator"
            ), committee.get("aggregator", {}).get("direction", "HOLD"))
            summary[2].metric("Baseline", committee.get("baseline_direction", "—"))
            summary[3].metric("Review", committee.get("review_status", "unavailable"))
            st.write("**Committee gate passed:**", committee.get("committee_gate_passed", False))
            st.write((
                "**Valid analysts:**"
            ), ", ".join(committee.get("valid_ai_analysts", [])) or "None")
            if committee.get("failed_ai_analysts"):
                st.write("**Failed analysts:**", ", ".join(committee["failed_ai_analysts"]))
            for opinion in committee.get("agent_opinions", []):
                st.markdown(
                    f"**{opinion.get('agent')}** · {opinion.get('direction')} · "
                    f"{opinion.get('confidence', 0):.0%} · "
                    f"{opinion.get('configured_model') or 'deterministic baseline'}"
                )
                st.caption(opinion.get("reasoning", ""))
            st.write("**Review chair:**", committee.get("review", {}))
            st.caption(committee.get("confidence_note", ""))

    st.divider()
    st.caption(
        "Screen scores are heuristic ranks, not calibrated probabilities. "
        "The committee gate is deliberately strict. A TRADE_SETUP is still only "
        "a research candidate; any eventual paper order must go through the "
        "existing manual-approval process."
    )
