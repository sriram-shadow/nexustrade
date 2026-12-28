"""Configuration endpoints — surface the active config and accept
runtime updates with deep-merge semantics.

The active config is the snapshot stored in :class:`RuntimeState` (set
by the orchestrator at startup) when available; otherwise a minimal
default. Updates are deep-merged so callers can patch nested keys
without clobbering siblings.
"""

from __future__ import annotations

import copy
import logging
import os
import re
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ValidationError

from nexustrade.core.config import NexusTradeConfig, load_config
from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.auth import require_api_auth, require_raw_config_access

router = APIRouter()
logger = logging.getLogger(__name__)

_SENSITIVE_PATTERNS = re.compile(
    r"(api_key|secret|password|token|passphrase|credential)", re.IGNORECASE
)


def _sanitize(config: Any) -> Any:
    """Recursively redact sensitive keys in mappings, including mappings in lists."""
    if isinstance(config, dict):
        sanitized: dict[str, Any] = {}
        for key, value in config.items():
            if _SENSITIVE_PATTERNS.search(str(key)):
                sanitized[key] = "***REDACTED***"
            else:
                sanitized[key] = _sanitize(value)
        return sanitized
    if isinstance(config, list):
        return [_sanitize(item) for item in config]
    return config


_DEFAULT_CONFIG: dict[str, Any] = {
    "version": "0.1.0",
    "llm": {"mode": "local", "provider": "ollama", "model": "llama3:8b"},
    "execution": {"mode": "paper"},
    "risk": {"max_position_pct": 0.05, "max_loss_pct": 0.02},
    "agents": {"enabled": [], "aggregation_mode": "weighted_confidence"},
    "markets": {},
    "notifications": {"channels": [], "events": {}},
}


def _get_active_config() -> dict[str, Any]:
    """Return runtime config, or load the selected YAML before runtime starts."""
    state = get_runtime_state()
    if state.config_snapshot:
        return state.config_snapshot

    config_path = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")
    try:
        return load_config(config_path).model_dump(mode="json")
    except Exception:
        logger.exception(
            "Could not load configured YAML %s for the config endpoint",
            config_path,
        )
        return copy.deepcopy(_DEFAULT_CONFIG)


def _set_active_config(cfg: dict[str, Any]) -> None:
    state = get_runtime_state()
    state.config_snapshot = cfg


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


_NON_RELOADABLE_SECTIONS = frozenset(
    {"execution", "risk", "data", "llm", "markets", "brokers"}
)


def _has_sensitive_keys(payload: Any) -> bool:
    """Recursively inspect mappings and lists for sensitive key names."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if _SENSITIVE_PATTERNS.search(str(k)):
                return True
            if _has_sensitive_keys(v):
                return True
    elif isinstance(payload, (list, tuple)):
        return any(_has_sensitive_keys(item) for item in payload)
    return False


class ConfigUpdate(BaseModel):
    config: dict[str, Any]


@router.get("", dependencies=[Depends(require_api_auth)])
async def get_config() -> dict[str, Any]:
    return _sanitize(_get_active_config())


@router.put("", dependencies=[Depends(require_api_auth)])
async def update_config(payload: ConfigUpdate) -> dict[str, Any]:
    """Deep-merge, validate, and apply safe configuration updates atomically.

    Sensitive keys are rejected outright (including inside nested lists).
    Hot-reloading live runtime sections is rejected while a runtime is active.
    """
    if _has_sensitive_keys(payload.config):
        raise HTTPException(
            status_code=400,
            detail="Cannot set sensitive keys via API. Use environment variables.",
        )

    from nexustrade.runtime.paper_loop import get_running_loop

    if get_running_loop() is not None:
        blocked = sorted(_NON_RELOADABLE_SECTIONS.intersection(payload.config.keys()))
        if blocked:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Safe hot-reload is unsupported for runtime section(s) {blocked} "
                    "while the runtime is initialized; stop and re-initialize to apply."
                ),
            )

    current = _get_active_config()
    merged = _deep_merge(current, payload.config)

    # Validate full merged config atomically when based on a full NexusTradeConfig shape.
    llm_section = merged.get("llm")
    if (
        isinstance(llm_section, dict)
        and {"fast", "deep"}.issubset(llm_section.keys())
        and "risk" in merged
        and merged != _DEFAULT_CONFIG
    ):
        try:
            NexusTradeConfig.model_validate(merged)
        except ValidationError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid configuration update: {exc.errors()[:5]}",
            ) from exc

    _set_active_config(merged)
    state = get_runtime_state()
    state.record_audit("config", "info", f"Config patched: {list(payload.config.keys())}")
    logger.info("Config updated: %s", list(payload.config.keys()))
    return _sanitize(merged)


@router.get("/raw", dependencies=[Depends(require_raw_config_access)])
async def get_raw_config() -> dict[str, Any]:
    """Return the active config WITHOUT redaction (fail-closed guard enforced)."""
    return _get_active_config()
