"""Tests for configuration API fallback to the selected YAML file."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from nexustrade.web.api import config as config_api


@pytest.mark.asyncio
async def test_config_endpoint_loads_selected_yaml_before_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = SimpleNamespace(config_snapshot=None)
    captured: dict[str, str] = {}

    class _Config:
        def model_dump(self, *, mode: str) -> dict[str, Any]:
            assert mode == "json"
            return {
                "markets": {"forex": {"symbols": ["EURUSD=X"]}},
                "data": {
                    "providers": [
                        {"name": "yahoo", "config": {"api_key": "do-not-expose"}}
                    ]
                },
            }

    def fake_load_config(path: str) -> _Config:
        captured["path"] = path
        return _Config()

    monkeypatch.setenv("NEXUSTRADE_CONFIG", "config/custom.yaml")
    monkeypatch.setattr(config_api, "get_runtime_state", lambda: state)
    monkeypatch.setattr(config_api, "load_config", fake_load_config)

    result = await config_api.get_config()

    assert captured["path"] == "config/custom.yaml"
    assert result["markets"]["forex"]["symbols"] == ["EURUSD=X"]
    assert result["data"]["providers"][0]["config"]["api_key"] == "***REDACTED***"


def test_runtime_snapshot_takes_precedence_over_yaml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = {"markets": {"us_equity": {"symbols": ["AAPL"]}}}
    state = SimpleNamespace(config_snapshot=snapshot)
    monkeypatch.setattr(config_api, "get_runtime_state", lambda: state)
    monkeypatch.setattr(
        config_api,
        "load_config",
        lambda *_: pytest.fail("YAML must not override the active runtime snapshot"),
    )

    assert config_api._get_active_config() is snapshot


def test_missing_yaml_uses_safe_minimal_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = SimpleNamespace(config_snapshot=None)
    monkeypatch.setattr(config_api, "get_runtime_state", lambda: state)
    monkeypatch.setattr(
        config_api,
        "load_config",
        lambda *_: (_ for _ in ()).throw(FileNotFoundError("missing config")),
    )

    result = config_api._get_active_config()

    assert result == config_api._DEFAULT_CONFIG
    assert result["markets"] == {}
