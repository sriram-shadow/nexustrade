"""Run a parallel, image-based XAUUSD chart benchmark against vision models.

Each model gets an independent worker and result file. Workers process the same
predefined chart challenges sequentially. No trading, broker, or NexusTrade runtime
components are called.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

DEFAULT_MODELS = ("gemini-3.8-flash",)
CHALLENGES = {
    1: "2026-11-19T17:15:00+00:00",
    3: "2026-11-24T16:30:00+00:00",
    5: "2026-11-30T00:00:00+00:00",
    8: "2026-12-04T07:30:00+00:00",
    10: "2026-12-09T07:00:00+00:00",
}
VISIBLE_CANDLES = 100
MAX_ATTEMPTS = 2
PRINT_LOCK = threading.Lock()


def log(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp must include a timezone: {value}")
    return parsed


def load_history(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("candles", payload.get("bars"))
    if not isinstance(payload, list) or len(payload) < VISIBLE_CANDLES:
        raise ValueError("History must be a JSON list of at least 100 OHLC candles.")

    candles: list[dict[str, Any]] = []
    previous_time: datetime | None = None
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Candle {index} is not an object.")
        timestamp = parse_timestamp(str(item["timestamp"]))
        if previous_time is not None and timestamp <= previous_time:
            raise ValueError("History timestamps must be strictly chronological and unique.")
        previous_time = timestamp
        candle = dict(item)
        candle["_parsed_timestamp"] = timestamp
        for field in ("open", "high", "low", "close"):
            value = float(item[field])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Candle {index} has invalid {field}: {item[field]}")
            candle[field] = value
        if (
            candle["high"] < max(candle["open"], candle["close"], candle["low"])
            or candle["low"] > min(candle["open"], candle["close"], candle["high"])
        ):
            raise ValueError(f"Candle {index} has inconsistent OHLC values.")
        candles.append(candle)
    return candles


def resolve_challenges(candles: list[dict[str, Any]]) -> dict[int, int]:
    timestamp_to_index = {
        (
            candle["_parsed_timestamp"]
            if "_parsed_timestamp" in candle
            else parse_timestamp(str(candle["timestamp"]))
        ): index
        for index, candle in enumerate(candles)
    }
    resolved: dict[int, int] = {}
    for chart_number, timestamp in CHALLENGES.items():
        anchor_time = parse_timestamp(timestamp)
        if anchor_time not in timestamp_to_index:
            raise ValueError(
                f"Chart {chart_number} anchor {timestamp} is missing from the history."
            )
        index = timestamp_to_index[anchor_time]
        if index < VISIBLE_CANDLES - 1:
            raise ValueError(f"Not enough preceding candles for chart {chart_number}.")
        resolved[chart_number] = index
    return resolved


def render_chart(
    visible: list[dict[str, Any]], chart_number: int, destination: Path
) -> None:
    try:
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError as exc:
        raise RuntimeError(
            "Chart rendering requires matplotlib. Install it with "
            "'.\\.venv\\Scripts\\python.exe -m pip install matplotlib'."
        ) from exc

    times = [item["_parsed_timestamp"] for item in visible]
    x_values = mdates.date2num(times)
    width = (x_values[-1] - x_values[0]) / max(len(visible), 1) * 0.62
    fig, axis = plt.subplots(figsize=(14, 7))
    for x_value, candle in zip(x_values, visible, strict=True):
        rising = candle["close"] >= candle["open"]
        candle_color = "#16865b" if rising else "#c44747"
        axis.vlines(
            x_value,
            candle["low"],
            candle["high"],
            color=candle_color,
            linewidth=1.0,
        )
        body_bottom = min(candle["open"], candle["close"])
        body_height = abs(candle["close"] - candle["open"])
        if body_height == 0:
            body_height = max(candle["close"] * 0.00002, 0.0001)
        axis.add_patch(
            Rectangle(
                (x_value - width / 2, body_bottom),
                width,
                body_height,
                facecolor=candle_color,
                edgecolor=candle_color,
                linewidth=0.8,
            )
        )

    axis.set_title(f"XAUUSD · 15-minute candles · Challenge {chart_number:02d}")
    axis.set_ylabel("Price (USD per troy ounce)")
    axis.set_xlabel("UTC time")
    axis.xaxis_date()
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=times[0].tzinfo))
    axis.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=140, bbox_inches="tight")
    plt.close(fig)


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def retry_delay(response: httpx.Response | None, default_wait: float) -> float:
    if response is None:
        return min(default_wait, 30.0)
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            return min(max(float(retry_after), 1.0), 120.0)
        except ValueError:
            pass
    try:
        body = response.json()
        retry_at_ms = body.get("error", {}).get("retryAtMs")
        if retry_at_ms:
            return min(max((float(retry_at_ms) / 1000.0) - time.time(), 1.0), 120.0)
    except (ValueError, TypeError, AttributeError):
        pass
    return min(default_wait, 90.0)


def extract_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError("Chat completion response contained no choices.")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "output_text")
        ]
        return "\n".join(parts)
    return str(content)


def model_matches(requested: str, actual: str) -> bool:
    normalized_requested = requested.casefold()
    normalized_actual = actual.casefold()
    return (
        normalized_actual == normalized_requested
        or normalized_actual.endswith("/" + normalized_requested)
        or normalized_requested in normalized_actual
    )


def _ema(values: list[float], period: int) -> float:
    multiplier = 2.0 / (period + 1)
    result = values[0]
    for value in values[1:]:
        result = value * multiplier + result * (1.0 - multiplier)
    return result


def build_market_context(visible: list[dict[str, Any]]) -> str:
    """Build transparent, prefix-only OHLC context from the visible candles."""
    if len(visible) < 50:
        raise ValueError("Structured market context requires at least 50 candles.")
    closes = [float(item["close"]) for item in visible]
    highs = [float(item["high"]) for item in visible]
    lows = [float(item["low"]) for item in visible]
    current = closes[-1]
    ema20 = _ema(closes, 20)
    ema50 = _ema(closes, 50)

    true_ranges: list[float] = []
    for index in range(1, len(visible)):
        true_ranges.append(max(
            highs[index] - lows[index],
            abs(highs[index] - closes[index - 1]),
            abs(lows[index] - closes[index - 1]),
        ))
    atr14 = sum(true_ranges[-14:]) / 14
    gains = [max(closes[i] - closes[i - 1], 0.0) for i in range(1, len(closes))]
    losses = [max(closes[i - 1] - closes[i], 0.0) for i in range(1, len(closes))]
    avg_gain = sum(gains[-14:]) / 14
    avg_loss = sum(losses[-14:]) / 14
    if avg_loss == 0:
        rsi14 = 100.0 if avg_gain else 50.0
    else:
        rsi14 = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))

    recent_high = max(highs[-20:])
    recent_low = min(lows[-20:])
    range_position = (
        (current - recent_low) / (recent_high - recent_low) * 100.0
        if recent_high > recent_low else 50.0
    )
    prior_close = closes[-6] if len(closes) >= 6 else closes[0]
    change_5 = current - prior_close
    last_bars = []
    for item in visible[-8:]:
        timestamp = item.get("timestamp", "")
        last_bars.append(
            f"{timestamp}: O={float(item['open']):.2f} "
            f"H={float(item['high']):.2f} L={float(item['low']):.2f} "
            f"C={float(item['close']):.2f}"
        )
    gaps = []
    for left, right in zip(visible, visible[1:]):
        left_time = left.get("_parsed_timestamp") or parse_timestamp(str(left["timestamp"]))
        right_time = right.get("_parsed_timestamp") or parse_timestamp(str(right["timestamp"]))
        minutes = (right_time - left_time).total_seconds() / 60.0
        if minutes > 15.0:
            gaps.append(f"{left['timestamp']} -> {right['timestamp']} ({minutes:g} minutes)")
    gap_text = "; ".join(gaps[-5:]) if gaps else "none detected"
    return (
        "STRUCTURED CONTEXT (calculated only from these same visible candles; "
        "no future data):\n"
        f"- Latest completed candle close: {current:.2f}\n"
        f"- EMA20: {ema20:.2f}; EMA50: {ema50:.2f}; "
        f"close vs EMA20: {current - ema20:+.2f}; close vs EMA50: {current - ema50:+.2f}\n"
        f"- Simple ATR14: {atr14:.2f} USD; ATR as % of price: {atr14 / current * 100:.3f}%\n"
        f"- RSI14 (simple average gain/loss): {rsi14:.1f}\n"
        f"- Last 5-candle close change: {change_5:+.2f} USD\n"
        f"- Last 20-candle range: {recent_low:.2f} to {recent_high:.2f}; "
        f"current position within range: {range_position:.1f}%\n"
        f"- Timestamp gaps in visible data: {gap_text}\n"
        "LAST 8 CANDLES (UTC, oldest first):\n"
        + "\n".join(last_bars)
    )


def validate_analysis_response(
    response_text: str, expected_current_price: float | None = None
) -> list[str]:
    """Return audit warnings without discarding the model's original response."""
    text_value = response_text.strip()
    if text_value.startswith("```"):
        text_value = re.sub(r"^```(?:json)?\s*", "", text_value, flags=re.IGNORECASE)
        text_value = re.sub(r"\s*```$", "", text_value)
    try:
        payload = json.loads(text_value)
    except (json.JSONDecodeError, TypeError):
        return ["Response is not valid JSON."]
    if not isinstance(payload, dict):
        return ["Response JSON must be an object."]
    warnings: list[str] = []
    for field in ("confidence", "setup_confidence"):
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
            warnings.append(f"{field} must be an integer from 1 to 100.")
    reported_current = payload.get("current_price")
    current = expected_current_price
    if current is None and isinstance(reported_current, (int, float)) and not isinstance(reported_current, bool):
        current = float(reported_current)
    if (
        expected_current_price is not None
        and isinstance(reported_current, (int, float))
        and not isinstance(reported_current, bool)
        and abs(float(reported_current) - expected_current_price) > max(0.05, expected_current_price * 0.0002)
    ):
        warnings.append(
            f"current_price differs from the latest visible candle close ({expected_current_price:.2f})."
        )
    if isinstance(current, (int, float)) and not isinstance(current, bool):
        for field, allowed in (
            ("support_zones", {"BELOW", "OVERLAPPING"}),
            ("resistance_zones", {"ABOVE", "OVERLAPPING"}),
        ):
            zones = payload.get(field)
            if not isinstance(zones, list):
                warnings.append(f"{field} must be an array.")
                continue
            for index, zone in enumerate(zones):
                if not isinstance(zone, dict):
                    warnings.append(f"{field}[{index}] must be a zone object.")
                    continue
                low, high = zone.get("low"), zone.get("high")
                relation = zone.get("relation_to_current_price")
                if (
                    not isinstance(low, (int, float))
                    or not isinstance(high, (int, float))
                    or low > high
                ):
                    warnings.append(f"{field}[{index}] has invalid low/high values.")
                if relation not in {"BELOW", "ABOVE", "OVERLAPPING"}:
                    warnings.append(f"{field}[{index}] has invalid price relation.")
                elif relation not in allowed:
                    warnings.append(
                        f"{field}[{index}] relation {relation} conflicts with {field}."
                    )
                elif isinstance(low, (int, float)) and isinstance(high, (int, float)):
                    actual = (
                        "BELOW" if high < current else
                        "ABOVE" if low > current else "OVERLAPPING"
                    )
                    if relation != actual:
                        warnings.append(
                            f"{field}[{index}] says {relation}, but numeric levels imply {actual}."
                        )
    return warnings


def call_model(
    *,
    model: str,
    image_path: Path,
    api_url: str,
    api_key: str,
    timeout: float,
    retry_wait: float,
    market_context: str | None = None,
) -> dict[str, Any]:
    if market_context is None:
        prompt = (
            "You are evaluating a historical XAUUSD 15-minute candlestick chart. "
            "Analyze only the 100 candles visible in this image. The image contains no "
            "future candles and no volume data. Do not assume volume is available. "
            "Return one concise JSON object with keys: decision (BUY, SELL, or NO_TRADE), "
            "confidence (0-100), entry, stop_loss, target_1, target_2, support_zones, "
            "resistance_zones, market_condition, reasoning, invalidation. Use null for "
            "prices when decision is NO_TRADE. Do not invent certainty or claim access "
            "to candles outside the image."
        )
    else:
        prompt = (
            "You are a careful XAUUSD market-structure analyst reading a historical 15-minute chart. "
            "Use the entire visible chart, not just the last candle. Explain what the market is doing "
            "across context (broad trend), structure (swing highs/lows), and immediate price action. "
            "Treat the structured OHLC context as a cross-check, not as a substitute for the image. "
            "If visual and numeric context conflict, explicitly flag the conflict and lower confidence. "
            "Do not infer volume, order flow, news, or data that is not supplied. "
            "Do not force a directional prediction: distinguish trend continuation, pullback, range, "
            "breakout, failed breakout, reversal attempt, and uncertainty. "
            "For levels, compare every zone with the latest close and classify its relation correctly: "
            "below, above, or overlapping. A broken support above price may be overhead resistance; "
            "do not label it current support. A broken resistance below price may be support only "
            "if price has reclaimed/held it. Do not invent precision beyond the chart. "
            "Return exactly one JSON object with keys: decision (BUY, SELL, NO_TRADE), "
            "direction_bias (BULLISH, BEARISH, NEUTRAL), confidence (integer 1-100 measuring "
            "confidence in the market diagnosis, not probability of profit), setup_confidence "
            "(integer 1-100, use 1-20 if no actionable setup), market_regime, higher_level_trend, "
            "short_term_structure, current_price, key_observations (array), support_zones, "
            "resistance_zones, invalidated_levels (array), entry, stop_loss, target_1, target_2, "
            "market_condition, reasoning, invalidation. Each zone must be an object with low, high, "
            "relation_to_current_price (BELOW, ABOVE, OVERLAPPING), role (SUPPORT, RESISTANCE, "
            "FORMER_SUPPORT, FORMER_RESISTANCE), and basis. Do not place a zone in support_zones "
            "if it is above current price. Do not place a zone in resistance_zones if it is below "
            "current price. Confidence must never be zero; if evidence is insufficient, use a low "
            "positive score and explain why. Use null for trade prices when decision is NO_TRADE. "
            "Do not claim future knowledge. "
            + market_context
        )
    headers = {"Authorization": f"Bearer {api_key}"}
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url(image_path)},
                    },
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 1600,
    }

    last_error = "Unknown provider error"
    attempts_made = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        attempts_made = attempt
        response: httpx.Response | None = None
        try:
            response = httpx.post(
                api_url,
                headers=headers,
                json=body,
                timeout=httpx.Timeout(timeout, connect=15.0),
            )
            if response.status_code >= 400:
                last_error = f"HTTP {response.status_code}: {response.text[:3000]}"
                retryable = response.status_code in (408, 429, 500, 502, 503, 504)
                if retryable and attempt < MAX_ATTEMPTS:
                    wait = retry_delay(response, retry_wait)
                    log(f"[{model}] HTTP {response.status_code}; one retry in {wait:.0f}s.")
                    time.sleep(wait)
                    continue
                break

            result = response.json()
            actual_model = str(result.get("model") or "")
            routed_via = response.headers.get("x-routed-via")
            if (not actual_model or actual_model.casefold() == "auto") and routed_via:
                actual_model = routed_via.split("/", 1)[1] if "/" in routed_via else routed_via
            fallback_attempts = response.headers.get("x-fallback-attempts")
            response_text = extract_text(result)
            finish_reason = str((result.get("choices") or [{}])[0].get("finish_reason") or "")
            if not response_text.strip():
                raise ValueError("Provider returned an empty model response.")
            if finish_reason == "length":
                return {
                    "status": "truncated",
                    "actual_model": actual_model,
                    "routed_via": routed_via,
                    "provider": routed_via.split("/", 1)[0] if routed_via else None,
                    "fallback_attempts": fallback_attempts,
                    "response": response_text,
                    "attempts": attempt,
                    "finish_reason": finish_reason,
                    "error": "Provider stopped at the output-token limit; response is incomplete.",
                }
            status = (
                "success"
                if (model.casefold() == "auto" and bool(actual_model or routed_via))
                or model_matches(model, actual_model)
                else "model_mismatch"
            )
            return {
                "status": status,
                "actual_model": actual_model,
                "routed_via": routed_via,
                "provider": routed_via.split("/", 1)[0] if routed_via else None,
                "fallback_attempts": fallback_attempts,
                "response": response_text,
                "attempts": attempt,
                "finish_reason": finish_reason,
                "error": None if status == "success" else (
                    f"Requested {model}, but gateway reported {actual_model or 'no model ID'}."
                ),
            }
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < MAX_ATTEMPTS:
                wait = retry_delay(response, retry_wait)
                log(f"[{model}] {last_error}; one retry in {wait:.0f}s.")
                time.sleep(wait)
        except (ValueError, KeyError, TypeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            break

    return {
        "status": "error",
        "actual_model": None,
        "routed_via": response.headers.get("x-routed-via") if response is not None else None,
        "provider": (
            response.headers.get("x-routed-via").split("/", 1)[0]
            if response is not None and response.headers.get("x-routed-via")
            else None
        ),
        "fallback_attempts": (
            response.headers.get("x-fallback-attempts") if response is not None else None
        ),
        "response": None,
        "attempts": attempts_made,
        "finish_reason": None,
        "error": last_error,
    }


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Existing results file is not a JSON list: {path}")
    return payload


def save_results(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(records, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def model_slug(model: str) -> str:
    return re.sub(r"[^a-z0-9.-]+", "-", model.casefold()).strip("-")


def run_model(
    model: str,
    challenges: dict[int, int],
    candles: list[dict[str, Any]],
    chart_paths: dict[int, Path],
    output_dir: Path,
    api_url: str,
    api_key: str,
    timeout: float,
    retry_wait: float,
    market_context_enabled: bool = False,
) -> dict[str, Any]:
    model_dir = output_dir / model_slug(model)
    results_path = model_dir / "predictions.json"
    records = load_results(results_path)
    completed = {
        int(record["chart"])
        for record in records
        if record.get("status") == "success"
        and record.get("response")
    }
    log(f"[{model}] Starting; already completed: {sorted(completed)}")

    for position, (chart_number, anchor_index) in enumerate(challenges.items(), start=1):
        if chart_number in completed:
            log(f"[{model}] Chart {chart_number} already saved; skipping.")
            continue

        visible = candles[anchor_index - VISIBLE_CANDLES + 1 : anchor_index + 1]
        first_visible = visible[0]["timestamp"]
        decision_timestamp = visible[-1]["timestamp"]
        started = time.monotonic()
        log(f"[{model}] Chart {position}/{len(challenges)} (challenge {chart_number}) · {decision_timestamp}")

        market_context = build_market_context(visible) if market_context_enabled else None
        outcome = call_model(
            model=model,
            image_path=chart_paths[chart_number],
            api_url=api_url,
            api_key=api_key,
            timeout=timeout,
            retry_wait=retry_wait,
            market_context=market_context,
        )
        record = {
            "chart": chart_number,
            "requested_model": model,
            "actual_model": outcome["actual_model"],
            "routed_via": outcome.get("routed_via"),
            "provider": outcome.get("provider"),
            "fallback_attempts": outcome.get("fallback_attempts"),
            "first_visible": first_visible,
            "decision_timestamp": decision_timestamp,
            "visible_candles": VISIBLE_CANDLES,
            "analysis_mode": "contextual" if market_context_enabled else "baseline",
            "image_file": str(chart_paths[chart_number]),
            "status": outcome["status"],
            "response": outcome["response"],
            "market_context": market_context,
            "analysis_validation_warnings": (
                validate_analysis_response(
                    outcome["response"], expected_current_price=float(visible[-1]["close"])
                )
                if market_context_enabled and outcome.get("response") else []
            ),
            "error": outcome["error"],
            "attempts": outcome["attempts"],
            "finish_reason": outcome.get("finish_reason"),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        records = [item for item in records if int(item.get("chart", -1)) != chart_number]
        records.append(record)
        records.sort(key=lambda item: int(item["chart"]))
        save_results(results_path, records)

        if outcome["status"] == "success":
            log(f"[{model}] Chart {chart_number} saved from {outcome['actual_model']}.")
        elif outcome["status"] == "model_mismatch":
            log(f"[{model}] Chart {chart_number} rejected: {outcome['error']}")
        else:
            log(f"[{model}] Chart {chart_number} failed: {outcome['error']}")

    successful = sum(
        1 for item in records if item.get("status") == "success" and item.get("response")
    )
    log(f"[{model}] Finished: {successful}/{len(challenges)} verified predictions. File: {results_path}")
    return {"model": model, "successful": successful, "results_file": str(results_path)}


def parse_models(value: str) -> tuple[str, ...]:
    models = tuple(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not models:
        raise ValueError("Provide at least one comma-separated model ID.")
    return models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Path to the exported XAUUSD 15m JSON candle list.")
    parser.add_argument(
        "--api-base",
        default="http://127.0.0.1:31415/v1",
        help="OpenAI-compatible API base URL (default: local FreeLLMAPI gateway).",
    )
    parser.add_argument("--output-dir", default="vision_parallel_test")
    parser.add_argument(
        "--models",
        type=parse_models,
        default=DEFAULT_MODELS,
        help="Comma-separated model IDs (use 'auto' for FreeLLMAPI automatic vision routing).",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=75.0)
    parser.add_argument("--retry-wait", type=float, default=65.0)
    parser.add_argument(
        "--include-market-context",
        action="store_true",
        help="Add prefix-only OHLC-derived indicators and recent candle values to the vision prompt.",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    api_key = os.environ.get("FREE_LLM_API_KEY")
    if not api_key:
        parser.error("FREE_LLM_API_KEY is missing from this PowerShell session.")

    candles = load_history(Path(args.history))
    challenges = resolve_challenges(candles)
    output_dir = Path(args.output_dir)
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    chart_paths: dict[int, Path] = {}
    for chart_number, anchor_index in challenges.items():
        chart_path = charts_dir / f"chart_{chart_number:02d}.png"
        visible = candles[anchor_index - VISIBLE_CANDLES + 1 : anchor_index + 1]
        render_chart(visible, chart_number, chart_path)
        chart_paths[chart_number] = chart_path

    api_url = args.api_base.rstrip("/") + "/chat/completions"
    models = args.models
    workers = min(args.workers, len(models))
    log("XAUUSD VISION BENCHMARK")
    log(f"Models: {', '.join(models)}")
    log(f"Charts: {', '.join(str(number) for number in challenges)}")
    log(f"History candles: {len(candles)}")
    log(f"Concurrent model workers: {workers}")
    log("Each model processes its charts sequentially; Auto may select different vision models per request.")
    log("Future candles are excluded from every chart image.")
    log(f"Structured OHLC context: {'enabled' if args.include_market_context else 'disabled (baseline prompt)'}")

    summaries: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                run_model,
                model,
                challenges,
                candles,
                chart_paths,
                output_dir,
                api_url,
                api_key,
                args.timeout,
                args.retry_wait,
                args.include_market_context,
            ): model
            for model in models
        }
        for future in as_completed(futures):
            model = futures[future]
            try:
                summaries.append(future.result())
            except Exception as exc:  # Keep other model workers running.
                log(f"[{model}] Worker stopped unexpectedly: {type(exc).__name__}: {exc}")
                summaries.append(
                    {"model": model, "successful": 0, "worker_error": str(exc)}
                )

    summary_path = output_dir / "summary.json"
    save_results(summary_path, summaries)
    log("ALL MODEL WORKERS FINISHED")
    for item in summaries:
        log(f"  {item['model']}: {item.get('successful', 0)}/{len(challenges)} verified predictions")
    log(f"Summary: {summary_path}")
    log("Research only: no NexusTrade agents, broker, orders, or paper loop were invoked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
