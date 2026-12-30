"""Streamlit page for the live, multi-timeframe gold opportunity finder."""
from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("NEXUSTRADE_API_URL", "http://localhost:8085").rstrip("/")
CONFIG_PATH = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")


def _post(path: str, payload: dict, timeout: float = 150.0) -> dict:
    try:
        response = httpx.post(f"{API_URL}{path}", json=payload, timeout=timeout)
        if response.status_code >= 400:
            return {"_error": f"{response.status_code}: {response.text[:500]}"}
        return response.json()
    except httpx.HTTPError as exc:
        return {"_error": f"Could not reach NexusTrade API at {API_URL}: {exc}"}


st.title("🥇 Gold Opportunity Finder")
st.caption(
    "Live XAUUSD OHLC analysis across independent chart timeframes, "
    "followed by one Qwen fast-channel review."
)
st.warning(
    "Research / paper mode only. This page fetches live market data and analyses "
    "closed candles. It never creates orders or executes trades."
)

with st.expander("Runtime setup", expanded=False):
    st.write(
        "The paper runtime must be initialized so its configured Deriv/Biquote "
        "data router is available."
    )
    if st.button("Initialize paper runtime (does not start the trading loop)", type="secondary"):
        with st.spinner("Initializing paper-only runtime..."):
            initialized = _post("/runtime/initialize", {"config_path": CONFIG_PATH}, timeout=45)
        if "_error" in initialized:
            st.error(initialized["_error"])
        else:
            st.success(
                f"Runtime: {initialized.get('status')} · "
                f"loop running: {initialized.get('loop_running', False)}"
            )

st.subheader("Charts to scan")
timeframes = st.multiselect(
    "Select independent XAUUSD chart timeframes",
    options=["15m", "1h", "4h"],
    default=["15m", "1h", "4h"],
    help=(
        "Each timeframe is fetched and screened separately. "
        "The LLM receives one combined review request."
    ),
)
st.caption("15m = short-term · 1h = intraday trend · 4h = broader trend")
run_scan = st.button(
    "🔍 Scan live gold market",
    type="primary",
    use_container_width=True,
    disabled=not timeframes,
)
if run_scan:
    with st.spinner("Fetching closed gold candles and requesting the Qwen review..."):
        result = _post(
            "/opportunities/scan",
            {"symbol": "XAUUSD", "timeframes": timeframes},
        )
    if "_error" in result:
        st.error(result["_error"])
    else:
        st.session_state["gold_opportunity_result"] = result

cached_result = st.session_state.get("gold_opportunity_result")
result = cached_result if isinstance(cached_result, dict) else {}
if result:
    st.divider()
    st.caption(
        f"Generated: {result.get('generated_at', '—')} · "
        f"Data: {result.get('data_mode', '—')}"
    )
    review = result.get("llm_review", {})
    st.subheader("Qwen review")
    if review.get("status") == "ok":
        cols = st.columns(4)
        cols[0].metric("Overall bias", review.get("overall_bias", "HOLD"))
        cols[1].metric("Confidence", f"{review.get('confidence', 0):.0%}")
        cols[2].metric("Decision", review.get("decision", "NO_TRADE"))
        cols[3].metric("LLM review", "Accepted")
        st.write("**Timeframe alignment:**", review.get("timeframe_alignment", "—"))
        st.write("**Invalidation:**", review.get("invalidation", "—"))
        if review.get("key_risks"):
            st.write("**Key risks**")
            for risk in review["key_risks"]:
                st.write(f"- {risk}")
    else:
        st.warning(
            "Qwen review unavailable or rejected. The deterministic screening "
            "results below remain visible; no LLM decision is assumed."
        )
        if review.get("error"):
            st.caption(review["error"])

    st.divider()
    st.subheader("Independent live charts")
    for item in result.get("timeframes", []):
        timeframe = item.get("timeframe", "?")
        with st.container(border=True):
            cols = st.columns(4)
            cols[0].metric(f"{timeframe} status", item.get("status", "—"))
            cols[1].metric("Last closed", item.get("price", "—"))
            cols[2].metric("RSI 14", item.get("rsi14", "—"))
            cols[3].metric("ATR %", item.get("atr_pct", "—"))
            chart_data = item.get("chart_data", [])
            if chart_data:
                frame = pd.DataFrame(chart_data)
                frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
                frame = frame.set_index("timestamp")
                st.line_chart(frame[["close"]], height=180, use_container_width=True)
            if item.get("status") == "candidate_for_review":
                st.markdown(
                    f"**{item.get('direction')} · {item.get('setup_type')} · "
                    f"screen score {item.get('score')}/100**"
                )
                for reason in item.get("reasons", []):
                    st.write(f"- {reason}")
            elif item.get("status") == "data_gap":
                st.warning(item.get("detail", "Data continuity check failed."))
            else:
                st.info("No qualifying setup on the latest closed candle.")

    st.divider()
    st.caption(
        "The screening score is a heuristic, not a calibrated probability. "
        "The LLM review is a second opinion, not an order signal. "
        "No orders were created by this scan."
    )
