"""Durable Strategy Lab configuration store and validated StrategyRegistry loader.

Single shared persistence layer used by both the authenticated ``/strategies``
API and the runtime ``IntelligencePipeline`` so saved user parameters,
enabled/disabled flags, market/symbol/direction filters, and immutable config
snapshot versions flow directly into actual strategy execution.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nexustrade.strategy.base import TIMEFRAME_SECONDS, BaseStrategy, StrategyConfig
from nexustrade.strategy.registry import StrategyRegistry


def default_strategy_config_db_path() -> Path:
    """Resolve the StrategyConfigStore SQLite path respecting NEXUSTRADE_STATE_DIR."""
    root = Path(os.getenv("NEXUSTRADE_STATE_DIR") or ".nexustrade")
    return root / "strategy_configs.sqlite3"


def compute_config_version(record: dict[str, Any]) -> str:
    """Compute a deterministic immutable SHA-256 fingerprint for a saved strategy config."""
    canonical = {
        "config_id": str(record.get("config_id", "")),
        "name": str(record.get("name", "")),
        "strategy_type": str(record.get("strategy_type", "")).strip().lower(),
        "timeframe": str(record.get("timeframe", "1d")).strip(),
        "higher_timeframe": record.get("higher_timeframe") or None,
        "allow_long": bool(record.get("allow_long", True)),
        "allow_short": bool(record.get("allow_short", True)),
        "markets": sorted(str(m).strip().lower() for m in (record.get("markets") or [])),
        "symbols": sorted(
            str(s).strip().upper() for s in (record.get("symbols") or []) if str(s).strip()
        ),
        "params": record.get("params") or {},
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def validate_strategy_params(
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


class StrategyConfigStore:
    """Durable SQLite store for user-saved strategy configurations."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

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
        enriched = dict(record)
        enriched["config_version"] = compute_config_version(enriched)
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
                        enriched["config_id"],
                        enriched["name"],
                        enriched["strategy_type"],
                        1 if enriched.get("enabled", True) else 0,
                        enriched["updated_at"],
                        json.dumps(enriched),
                    ),
                )
        finally:
            conn.close()
        return enriched

    def load(self, config_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM strategy_configs WHERE config_id = ?",
                (config_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        rec = json.loads(row[0])
        rec.setdefault("config_version", compute_config_version(rec))
        return rec

    def list_all(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM strategy_configs ORDER BY updated_at DESC"
            ).fetchall()
        finally:
            conn.close()
        items: list[dict[str, Any]] = []
        for (payload_json,) in rows:
            rec = json.loads(payload_json)
            rec.setdefault("config_version", compute_config_version(rec))
            items.append(rec)
        return items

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


@dataclass
class SavedStrategiesLoadResult:
    """Validated runtime strategy instances plus explicit skipped/invalid audit entries."""

    strategies: list[BaseStrategy] = field(default_factory=list)
    total_saved: int = 0
    disabled_configs: list[str] = field(default_factory=list)
    invalid_configs: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_saved_strategies(
    store: StrategyConfigStore,
    *,
    registry: StrategyRegistry | None = None,
    config_ids: Sequence[str] | None = None,
    strategy_types: Sequence[str] | None = None,
) -> SavedStrategiesLoadResult:
    """Load, validate, and instantiate enabled Strategy Lab configs via StrategyRegistry.

    Invalid or disabled configurations are reported explicitly and never crash
    the runtime or silently fall back to unconfigured defaults.
    """
    reg = registry or StrategyRegistry.default()
    all_records = store.list_all()
    result = SavedStrategiesLoadResult(total_saved=len(all_records))

    wanted_ids = {cid.strip() for cid in (config_ids or []) if cid and cid.strip()}
    wanted_types = {st.strip().lower() for st in (strategy_types or []) if st and st.strip()}

    seen_ids: set[str] = set()
    for rec in all_records:
        cid = str(rec.get("config_id") or "").strip()
        if not cid:
            result.invalid_configs.append({"config_id": "<missing>", "error": "Missing config_id"})
            result.warnings.append("Skipped saved strategy config with missing config_id")
            continue
        if cid in seen_ids:
            continue
        seen_ids.add(cid)

        if wanted_ids and cid not in wanted_ids:
            continue

        stype = str(rec.get("strategy_type") or "").strip().lower()
        if wanted_types and stype not in wanted_types and cid not in wanted_ids:
            continue

        name = str(rec.get("name") or stype or cid).strip()
        if not bool(rec.get("enabled", True)):
            result.disabled_configs.append(cid)
            result.warnings.append(f"Skipped disabled strategy config '{name}' ({cid})")
            continue

        tf = str(rec.get("timeframe") or "1d").strip()
        if tf not in TIMEFRAME_SECONDS:
            err = f"Unsupported timeframe {tf!r}"
            result.invalid_configs.append({"config_id": cid, "name": name, "error": err})
            result.warnings.append(f"Invalid strategy config '{name}' ({cid}): {err}")
            continue

        htf_raw = rec.get("higher_timeframe")
        htf = str(htf_raw).strip() if htf_raw else None
        if htf is not None and htf not in TIMEFRAME_SECONDS:
            err = f"Unsupported higher_timeframe {htf!r}"
            result.invalid_configs.append({"config_id": cid, "name": name, "error": err})
            result.warnings.append(f"Invalid strategy config '{name}' ({cid}): {err}")
            continue

        raw_params = rec.get("params")
        if not isinstance(raw_params, dict):
            err = "params must be a mapping"
            result.invalid_configs.append({"config_id": cid, "name": name, "error": err})
            result.warnings.append(f"Invalid strategy config '{name}' ({cid}): {err}")
            continue

        merged_params, errors = validate_strategy_params(reg, stype, raw_params)
        if errors:
            err = "; ".join(errors)
            result.invalid_configs.append({"config_id": cid, "name": name, "error": err})
            result.warnings.append(f"Invalid strategy config '{name}' ({cid}): {err}")
            continue

        version = str(rec.get("config_version") or compute_config_version(rec))
        markets = [str(m).strip().lower() for m in (rec.get("markets") or []) if str(m).strip()]
        symbols = [str(s).strip().upper() for s in (rec.get("symbols") or []) if str(s).strip()]
        allow_long = bool(rec.get("allow_long", True))
        allow_short = bool(rec.get("allow_short", True))

        snapshot = {
            "config_id": cid,
            "config_version": version,
            "name": name,
            "strategy_type": stype,
            "timeframe": tf,
            "higher_timeframe": htf,
            "allow_long": allow_long,
            "allow_short": allow_short,
            "markets": markets,
            "symbols": symbols,
            "params": dict(merged_params),
            "updated_at": rec.get("updated_at"),
        }

        try:
            strat_cfg = StrategyConfig(
                name=name,
                strategy_id=cid,
                version=version[:12],
                description=str(rec.get("description") or ""),
                markets=markets
                or ["us_equity", "india_equity", "forex", "precious_metals", "crypto"],
                symbols=symbols,
                primary_timeframe=tf,
                higher_timeframe=htf,
                allow_long=allow_long,
                allow_short=allow_short,
                params=dict(merged_params),
                metadata={
                    "config_id": cid,
                    "config_version": version,
                    "strategy_type": stype,
                    "config_snapshot": snapshot,
                },
            )
            strat_instance = reg.create(stype, config=strat_cfg)
        except Exception as exc:
            err = f"Instantiation failed: {exc}"
            result.invalid_configs.append({"config_id": cid, "name": name, "error": err})
            result.warnings.append(f"Invalid strategy config '{name}' ({cid}): {err}")
            continue

        result.strategies.append(strat_instance)

    return result
