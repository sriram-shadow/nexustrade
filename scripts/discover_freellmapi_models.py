"""Discover working models through a local FreeLLMAPI OpenAI-compatible gateway.

This utility is deliberately standalone: it does not import NexusTrade agents,
brokers, execution, risk, or runtime modules. Requests are sequential, with one
attempt per model per stage. Results are checkpointed after every model.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:31415/v1"
TEXT_PROMPT = "Reply with exactly this text and nothing else: HELLO_OK"
VISION_PROMPT = (
    "Look at this image. Reply with exactly: VISION_OK. "
    "If you cannot inspect the image, say IMAGE_NOT_SUPPORTED."
)
DEFAULT_IMAGE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/8/84/"
    "Example.svg/512px-Example.svg.png"
)
DEFAULT_OUTPUT = Path("vision_model_discovery/results.json")
MAX_RESPONSE_CHARS = 1000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_results(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "created_at": utc_now(), "results": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"Invalid discovery results file: {path}")
    return payload


def save_results(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def result_key(stage: str, model_id: str) -> str:
    return f"{stage}:{model_id}"


def ready_models(client: httpx.Client) -> list[dict[str, Any]]:
    response = client.get("models", params={"execution_status": "ready"})
    response.raise_for_status()
    payload = response.json()
    models = payload.get("data", []) if isinstance(payload, dict) else []
    if not isinstance(models, list):
        raise ValueError("Model catalogue response does not contain a data list.")
    unique: dict[str, dict[str, Any]] = {}
    for item in models:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        unique.setdefault(str(item["id"]), item)
    return sorted(unique.values(), key=lambda item: str(item["id"]).casefold())


def _response_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "output_text")
        ).strip()
    return str(content).strip()


def run_one(
    client: httpx.Client,
    model_id: str,
    stage: str,
    image_url: str,
) -> dict[str, Any]:
    started = time.monotonic()
    record: dict[str, Any] = {
        "stage": stage,
        "model_id": model_id,
        "tested_at": utc_now(),
        "status": "error",
        "http_status": None,
        "routed_via": None,
        "fallback_attempts": None,
        "response_model": None,
        "latency_seconds": None,
        "exact_match": False,
        "response_text": "",
        "error": None,
    }
    if stage == "text":
        content: Any = TEXT_PROMPT
    else:
        content = [
            {"type": "text", "text": VISION_PROMPT},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
    try:
        response = client.post(
            "chat/completions",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 40,
                "temperature": 0,
            },
        )
        record["http_status"] = response.status_code
        record["routed_via"] = response.headers.get("X-Routed-Via")
        record["fallback_attempts"] = response.headers.get("X-Fallback-Attempts")
        response.raise_for_status()
        payload = response.json()
        record["response_model"] = payload.get("model")
        text = _response_text(payload)
        record["response_text"] = text[:MAX_RESPONSE_CHARS]
        record["exact_match"] = text == ("HELLO_OK" if stage == "text" else "VISION_OK")
        record["status"] = "responded" if text else "empty_response"
    except httpx.HTTPStatusError as exc:
        record["http_status"] = exc.response.status_code
        record["routed_via"] = exc.response.headers.get("X-Routed-Via")
        record["fallback_attempts"] = exc.response.headers.get("X-Fallback-Attempts")
        try:
            detail = exc.response.text
        except Exception:
            detail = str(exc)
        record["error"] = detail[:MAX_RESPONSE_CHARS]
        if exc.response.status_code == 429:
            record["status"] = "rate_limited"
        elif exc.response.status_code in (404, 410):
            record["status"] = "not_found_or_retired"
        elif exc.response.status_code >= 500:
            record["status"] = "service_unavailable"
        else:
            record["status"] = "http_error"
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        record["status"] = "connection_error"
        record["error"] = str(exc)[:MAX_RESPONSE_CHARS]
    except (ValueError, KeyError, TypeError) as exc:
        record["status"] = "invalid_response"
        record["error"] = str(exc)[:MAX_RESPONSE_CHARS]
    record["latency_seconds"] = round(time.monotonic() - started, 3)
    return record


def print_summary(payload: dict[str, Any]) -> None:
    records = payload["results"]
    print("\nDiscovery summary")
    print("=================")
    for stage in ("text", "vision"):
        selected = [item for item in records if item.get("stage") == stage]
        if not selected:
            continue
        responded = sum(item.get("status") == "responded" for item in selected)
        exact = sum(bool(item.get("exact_match")) for item in selected)
        print(f"{stage}: {responded}/{len(selected)} responded; {exact} exact matches")
    providers: dict[str, int] = {}
    for item in records:
        provider = item.get("routed_via")
        if provider:
            providers[provider] = providers.get(provider, 0) + 1
    if providers:
        print("Observed routed providers:")
        for provider, count in sorted(providers.items()):
            print(f"  {provider}: {count}")
    print("Saved results: discovery results file")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("FREELLMAPI_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument(
        "--api-key",
        default=os.getenv("NEXUS__LLM__FAST__API_KEY") or os.getenv("FREELLMAPI_API_KEY"),
        help="Optional; otherwise read from the configured environment variable.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-models", type=int, default=50,
                        help="Maximum new models in this run; use 0 for all ready models.")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--vision-models-file", type=Path,
                        help="Optional newline-separated model IDs for a separate vision pass.")
    parser.add_argument("--image-url", default=DEFAULT_IMAGE_URL)
    parser.add_argument("--rescan", action="store_true",
                        help="Explicitly allow retesting model/stage pairs already in the results file.")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("NEXUS__LLM__FAST__API_KEY")
    if not api_key:
        api_key = getpass.getpass("FreeLLMAPI Static API Key: ").strip()
    if not api_key:
        parser.error("An API key is required.")

    headers = {"Authorization": f"Bearer {api_key}"}
    payload = load_results(args.output)
    completed = {
        result_key(str(item.get("stage")), str(item.get("model_id")))
        for item in payload["results"]
    }
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    timeout = httpx.Timeout(args.timeout)
    with httpx.Client(
        base_url=args.base_url.rstrip("/") + "/",
        headers=headers,
        timeout=timeout,
        limits=limits,
    ) as client:
        try:
            models = ready_models(client)
        except (httpx.HTTPError, ValueError) as exc:
            print(f"Could not read ready model catalogue: {exc}", file=sys.stderr)
            return 2

        vision_ids: list[str] = []
        if args.vision_models_file:
            vision_ids = [
                line.strip() for line in args.vision_models_file.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
        if vision_ids:
            # Supplying a vision candidate file runs only the separate vision pass.
            stages = [("vision", list(dict.fromkeys(vision_ids)))]
        else:
            stages = [("text", [str(item["id"]) for item in models])]

        remaining_budget = args.max_models if args.max_models > 0 else None
        for stage, model_ids in stages:
            for model_id in model_ids:
                key = result_key(stage, model_id)
                if key in completed and not args.rescan:
                    continue
                if remaining_budget is not None and remaining_budget <= 0:
                    break
                print(f"[{stage}] {model_id}", flush=True)
                record = run_one(client, model_id, stage, args.image_url)
                payload["results"].append(record)
                completed.add(key)
                save_results(args.output, payload)
                print(
                    f"  {record['status']} | HTTP {record['http_status']} | "
                    f"route={record['routed_via'] or 'not reported'}",
                    flush=True,
                )
                if remaining_budget is not None:
                    remaining_budget -= 1
            if remaining_budget is not None and remaining_budget <= 0:
                break

    print_summary(payload)
    print(f"Full result file: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
