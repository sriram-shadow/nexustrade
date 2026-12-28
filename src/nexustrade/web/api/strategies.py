"""Authenticated Strategy Management API built directly on Phase 4 StrategyRegistry."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from nexustrade.strategy import StrategyRegistry
from nexustrade.strategy.parser import parse_strategy_from_dict
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


class StrategyConfigStore:
    """Durable SQLite store for user-saved strategy configurations."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS strategy_configs (
                        config_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        strategy_type TEXT NOT NULL,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO strategy_configs (
                        config_id, name, strategy_type, enabled, updated_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["config_id"],
                        record["name"],
                        record["strategy_type"],
                        1 if record.get("enabled", True) else 0,
                        record["updated_at"],
                        json.dumps(record),
                    ),
                )
        finally:
            conn.close()
        return record

    def load(self, config_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM strategy_configs WHERE config_id = ?",
                (config_id,),
            ).fetchone()
        finally:
            conn.close()
        return json.loads(row[0]) if row is not None else None

    def list_all(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM strategy_configs ORDER BY updated_at DESC"
            ).fetchall()
        finally:
            conn.close()
        return [json.loads(r[0]) for r in rows]

    def delete(self, config_id: str) -> bool:
        conn = self._connect()
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM strategy_configs WHERE config_id = ?",
                    (config_id,),
                )
                return cursor.rowcount > 0
        finally:
            conn.close()


def _registry() -> StrategyRegistry:
    return StrategyRegistry.default()


def _config_store() -> StrategyConfigStore:
    return StrategyConfigStore(Path(".nexustrade") / "strategy_configs.sqlite3")


def _describe_strategy(registry: StrategyRegistry, strategy_type: str) -> dict[str, Any]:
    cls = registry.get_class(strategy_type)
    defaults = cls.default_params()
    param_schema: dict[str, dict[str, Any]] = {}
    for pname, default_val in defaults.items():
        if isinstance(default_val, bool):
            ptype = "boolean"
        elif isinstance(default_val, int):
            ptype = "integer"
        elif isinstance(default_val, float):
            ptype = "number"
        else:
            ptype = "string"
        param_schema[pname] = {
            "type": ptype,
            "default": default_val,
        }
    return {
        "strategy_type": cls.strategy_type,
        "class_name": cls.__name__,
        "description": (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else "",
        "default_params": defaults,
        "parameter_schema": param_schema,
    }


def _validate_params_against_strategy(
    registry: StrategyRegistry,
    strategy_type: str,
    params: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Validate parameter names, types, and strategy constructor constraints."""
    errors: list[str] = []
    try:
        cls = registry.get_class(strategy_type)
    except KeyError as exc:
        return {}, [str(exc)]

    defaults = cls.default_params()
    unknown = sorted(set(params.keys()) - set(defaults.keys()))
    if unknown:
        errors.append(
            f"Unsupported parameter(s) for {strategy_type!r}: {unknown}. "
            f"Supported: {sorted(defaults.keys())}"
        )

    merged = dict(defaults)
    for k, v in params.items():
        if k not in defaults:
            continue
        expected = defaults[k]
        if isinstance(expected, bool) and not isinstance(v, bool):
            errors.append(f"Parameter {k!r} must be a boolean.")
            continue
        if isinstance(expected, int) and not isinstance(expected, bool):
            if isinstance(v, bool) or not isinstance(v, int):
                errors.append(f"Parameter {k!r} must be an integer.")
                continue
        if isinstance(expected, float):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errors.append(f"Parameter {k!r} must be a number.")
                continue
        merged[k] = v

    if not errors:
        try:
            registry.create(strategy_type, **merged)
        except Exception as exc:
            errors.append(f"Strategy validation failed: {exc}")

    return merged, errors


class StrategyValidateRequest(BaseModel):
    strategy_type: str
    params: dict[str, Any] = Field(default_factory=dict)


class StrategyYamlRequest(BaseModel):
    yaml_content: str


class StrategyExportRequest(BaseModel):
    name: str
    strategy_type: str
    timeframe: str = "1d"
    higher_timeframe: str | None = None
    allow_long: bool = True
    allow_short: bool = True
    markets: list[str] = Field(default_factory=lambda: ["us_equity", "india_equity"])
    symbols: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    description: str = ""


class SaveStrategyConfigRequest(BaseModel):
    config_id: str | None = None
    name: str
    strategy_type: str
    timeframe: str = "1d"
    higher_timeframe: str | None = None
    allow_long: bool = True
    allow_short: bool = True
    markets: list[str] = Field(default_factory=lambda: ["us_equity", "india_equity"])
    symbols: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    enabled: bool = True


class ToggleStrategyConfigRequest(BaseModel):
    enabled: bool


@router.get("")
async def list_strategies() -> list[dict[str, Any]]:
    """List all registered Phase 4 strategies directly from StrategyRegistry."""
    reg = _registry()
    return [_describe_strategy(reg, stype) for stype in reg.list_types()]


@router.get("/configs")
async def list_saved_strategy_configs() -> list[dict[str, Any]]:
    """List user-saved strategy configurations."""
    return _config_store().list_all()


@router.post("/configs")
async def save_strategy_config(payload: SaveStrategyConfigRequest) -> dict[str, Any]:
    """Validate and persist a user strategy configuration atomically."""
    reg = _registry()
    merged, errors = _validate_params_against_strategy(reg, payload.strategy_type, payload.params)
    if errors:
        raise HTTPException(400, "; ".join(errors))

    name = payload.name.strip()
    if not name:
        raise HTTPException(400, "Configuration name must not be empty.")

    cfg_id = payload.config_id.strip() if payload.config_id and payload.config_id.strip() else f"sc_{uuid.uuid4().hex[:12]}"
    record = {
        "config_id": cfg_id,
        "name": name,
        "strategy_type": payload.strategy_type.strip().lower(),
        "description": payload.description,
        "timeframe": payload.timeframe,
        "higher_timeframe": payload.higher_timeframe,
        "allow_long": payload.allow_long,
        "allow_short": payload.allow_short,
        "markets": list(payload.markets),
        "symbols": [s.strip().upper() for s in payload.symbols if s.strip()],
        "params": merged,
        "enabled": bool(payload.enabled),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    return _config_store().save(record)


@router.get("/configs/{config_id}")
async def get_saved_strategy_config(config_id: str) -> dict[str, Any]:
    rec = _config_store().load(config_id)
    if rec is None:
        raise HTTPException(404, f"Strategy config {config_id!r} not found.")
    return rec


@router.post("/configs/{config_id}/toggle")
async def toggle_strategy_config(
    config_id: str,
    payload: ToggleStrategyConfigRequest,
) -> dict[str, Any]:
    store = _config_store()
    rec = store.load(config_id)
    if rec is None:
        raise HTTPException(404, f"Strategy config {config_id!r} not found.")
    rec["enabled"] = bool(payload.enabled)
    rec["updated_at"] = datetime.now(UTC).isoformat()
    return store.save(rec)


@router.delete("/configs/{config_id}")
async def delete_strategy_config(config_id: str) -> dict[str, Any]:
    deleted = _config_store().delete(config_id)
    if not deleted:
        raise HTTPException(404, f"Strategy config {config_id!r} not found.")
    return {"deleted": True, "config_id": config_id}


@router.post("/validate")
async def validate_strategy_params(payload: StrategyValidateRequest) -> dict[str, Any]:
    """Validate parameter names, types, and constraints against StrategyRegistry."""
    reg = _registry()
    merged, errors = _validate_params_against_strategy(reg, payload.strategy_type, payload.params)
    return {
        "valid": len(errors) == 0,
        "strategy_type": payload.strategy_type.strip().lower(),
        "validated_params": merged if not errors else {},
        "errors": errors,
    }


@router.post("/yaml/import")
async def import_strategy_yaml(payload: StrategyYamlRequest) -> dict[str, Any]:
    """Parse and strictly validate a custom YAML strategy definition."""
    try:
        parsed = yaml.safe_load(payload.yaml_content)
    except yaml.YAMLError as exc:
        raise HTTPException(400, f"Invalid YAML syntax: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(400, "YAML strategy definition must be a mapping.")

    try:
        definition = parse_strategy_from_dict(parsed)
    except Exception as exc:
        raise HTTPException(400, f"Invalid strategy YAML definition: {exc}") from exc

    reg = _registry()
    if definition.strategy_type:
        merged, errors = _validate_params_against_strategy(
            reg, definition.strategy_type, dict(definition.params)
        )
        if errors:
            raise HTTPException(400, "; ".join(errors))
    else:
        merged = dict(definition.params)

    return {
        "valid": True,
        "name": definition.name,
        "strategy_type": definition.strategy_type,
        "timeframe": definition.timeframe,
        "higher_timeframe": definition.higher_timeframe,
        "allow_long": definition.allow_long,
        "allow_short": definition.allow_short,
        "markets": list(definition.markets),
        "symbols": list(definition.symbols),
        "description": definition.description,
        "params": merged,
    }


@router.post("/yaml/export")
async def export_strategy_yaml(payload: StrategyExportRequest) -> dict[str, Any]:
    """Validate and export a strategy configuration to canonical YAML."""
    reg = _registry()
    merged, errors = _validate_params_against_strategy(reg, payload.strategy_type, payload.params)
    if errors:
        raise HTTPException(400, "; ".join(errors))

    doc: dict[str, Any] = {
        "name": payload.name.strip() or payload.strategy_type,
        "strategy_type": payload.strategy_type.strip().lower(),
        "description": payload.description,
        "timeframe": payload.timeframe,
        "allow_long": payload.allow_long,
        "allow_short": payload.allow_short,
        "markets": list(payload.markets),
        "params": merged,
    }
    if payload.higher_timeframe:
        doc["higher_timeframe"] = payload.higher_timeframe
    if payload.symbols:
        doc["symbols"] = [s.strip().upper() for s in payload.symbols if s.strip()]
    return {
        "yaml": yaml.safe_dump(doc, sort_keys=False),
        "config": doc,
    }


@router.get("/{strategy_type}")
async def get_strategy_details(strategy_type: str) -> dict[str, Any]:
    """Retrieve description, defaults, and parameter schema for one registered strategy."""
    reg = _registry()
    try:
        return _describe_strategy(reg, strategy_type)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
