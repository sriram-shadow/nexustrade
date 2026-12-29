"""SQLite persistence for AI Command Center tasks, audit logs, and confirmations."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from nexustrade.command_center.models import (
    CommandCenterTask,
    ProposedAction,
    TaskStatus,
    ToolAuditRecord,
    redact_secrets,
)


def default_command_center_db_path() -> Path:
    """Resolve Command Center SQLite path respecting NEXUSTRADE_STATE_DIR."""
    root = Path(os.getenv("NEXUSTRADE_STATE_DIR") or ".nexustrade")
    return root / "command_center.sqlite3"


class CommandCenterStore:
    """Durable SQLite repository matching existing NexusTrade store conventions."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = Path(db_path) if db_path is not None else default_command_center_db_path()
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
                    CREATE TABLE IF NOT EXISTS cc_tasks (
                        task_id TEXT PRIMARY KEY,
                        actor TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        task_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cc_tool_audit (
                        audit_id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        tool_name TEXT NOT NULL,
                        permission TEXT NOT NULL,
                        confirmation_status TEXT NOT NULL,
                        status TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        completed_at TEXT NOT NULL,
                        record_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_cc_audit_task
                    ON cc_tool_audit(task_id, started_at)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cc_confirmations (
                        confirmation_id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL,
                        tool_name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL,
                        action_json TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def save_task(self, task: CommandCenterTask) -> None:
        task.updated_at = datetime.now(UTC)
        safe_payload = redact_secrets(task.model_dump(mode="json"))
        # Preserve the server-verified non-secret actor identifier (e.g. api_token:<12-hex>
        # SHA-256 prefix) so M2 ownership checks match reliably after SQLite round-trip.
        safe_payload["actor"] = task.actor
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO cc_tasks (
                        task_id, actor, status, created_at, updated_at, task_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task.task_id,
                        task.actor,
                        task.status.value,
                        task.created_at.isoformat(),
                        task.updated_at.isoformat(),
                        json.dumps(safe_payload, ensure_ascii=True),
                    ),
                )
        finally:
            conn.close()

    def load_task(self, task_id: str) -> CommandCenterTask | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT task_json FROM cc_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return CommandCenterTask.model_validate_json(row[0])

    def list_tasks(
        self,
        *,
        status: TaskStatus | None = None,
        limit: int = 50,
    ) -> list[CommandCenterTask]:
        bounded = max(1, min(limit, 200))
        conn = self._connect()
        try:
            if status is not None:
                rows = conn.execute(
                    """
                    SELECT task_json FROM cc_tasks
                    WHERE status = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (status.value, bounded),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT task_json FROM cc_tasks
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (bounded,),
                ).fetchall()
        finally:
            conn.close()
        return [CommandCenterTask.model_validate_json(r[0]) for r in rows]

    def record_audit(self, record: ToolAuditRecord) -> None:
        safe = record.model_copy(
            update={
                "arguments_redacted": redact_secrets(record.arguments_redacted),
                "result_summary": redact_secrets(record.result_summary),
                "error": redact_secrets(record.error) if record.error else None,
            }
        )
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO cc_tool_audit (
                        audit_id, task_id, actor, tool_name, permission,
                        confirmation_status, status, started_at, completed_at, record_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        safe.audit_id,
                        safe.task_id,
                        safe.actor,
                        safe.tool_name,
                        safe.permission.value,
                        safe.confirmation_status,
                        safe.status.value,
                        safe.started_at.isoformat(),
                        safe.completed_at.isoformat(),
                        safe.model_dump_json(),
                    ),
                )
        finally:
            conn.close()

    def list_audit(
        self,
        *,
        task_id: str | None = None,
        limit: int = 100,
    ) -> list[ToolAuditRecord]:
        bounded = max(1, min(limit, 500))
        conn = self._connect()
        try:
            if task_id:
                rows = conn.execute(
                    """
                    SELECT record_json FROM cc_tool_audit
                    WHERE task_id = ?
                    ORDER BY started_at ASC
                    LIMIT ?
                    """,
                    (task_id, bounded),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT record_json FROM cc_tool_audit
                    ORDER BY started_at DESC
                    LIMIT ?
                    """,
                    (bounded,),
                ).fetchall()
        finally:
            conn.close()
        return [ToolAuditRecord.model_validate_json(r[0]) for r in rows]

    def save_confirmation(self, action: ProposedAction) -> None:
        safe_payload = redact_secrets(action.model_dump(mode="json"))
        if action.decided_by is not None:
            safe_payload["decided_by"] = action.decided_by
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO cc_confirmations (
                        confirmation_id, task_id, tool_name, status,
                        created_at, expires_at, action_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        action.confirmation_id,
                        action.task_id,
                        action.tool_name,
                        action.status,
                        action.created_at.isoformat(),
                        action.expires_at.isoformat(),
                        json.dumps(safe_payload, ensure_ascii=True),
                    ),
                )
        finally:
            conn.close()

    def load_confirmation(self, confirmation_id: str) -> ProposedAction | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT action_json FROM cc_confirmations WHERE confirmation_id = ?",
                (confirmation_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return ProposedAction.model_validate_json(row[0])

    def list_confirmations_for_task(self, task_id: str) -> list[ProposedAction]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT action_json FROM cc_confirmations
                WHERE task_id = ?
                ORDER BY created_at ASC
                """,
                (task_id,),
            ).fetchall()
        finally:
            conn.close()
        return [ProposedAction.model_validate_json(r[0]) for r in rows]

    def claim_confirmation(
        self,
        confirmation_id: str,
        task_id: str,
        *,
        new_status: str,
        actor: str,
        decided_at: datetime,
    ) -> tuple[ProposedAction | None, str]:
        """Atomically claim a pending confirmation inside a BEGIN IMMEDIATE transaction.

        Returns ``(claimed_action, "claimed")`` ONLY for the single winner that
        transitions ``status`` from ``'pending'`` to ``new_status``.
        Returns ``(existing_or_none, reason)`` where ``reason`` is one of:
        ``"not_found"``, ``"expired"``, or ``"already_<status>"``.
        """
        conn = self._connect()
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT status, expires_at, action_json
                FROM cc_confirmations
                WHERE confirmation_id = ? AND task_id = ?
                """,
                (confirmation_id, task_id),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None, "not_found"

            cur_status, _exp_raw, action_json = row
            action = ProposedAction.model_validate_json(action_json)
            if cur_status != "pending":
                conn.execute("ROLLBACK")
                return action, f"already_{cur_status}"

            if decided_at > action.expires_at:
                expired = action.model_copy(
                    update={
                        "status": "expired",
                        "decided_at": decided_at,
                        "decided_by": actor,
                    }
                )
                safe_exp = redact_secrets(expired.model_dump(mode="json"))
                safe_exp["decided_by"] = actor
                conn.execute(
                    """
                    UPDATE cc_confirmations
                    SET status = 'expired', action_json = ?
                    WHERE confirmation_id = ? AND task_id = ? AND status = 'pending'
                    """,
                    (json.dumps(safe_exp, ensure_ascii=True), confirmation_id, task_id),
                )
                conn.execute("COMMIT")
                return expired, "expired"

            updated = action.model_copy(
                update={
                    "status": new_status,
                    "decided_at": decided_at,
                    "decided_by": actor,
                }
            )
            safe_upd = redact_secrets(updated.model_dump(mode="json"))
            safe_upd["decided_by"] = actor
            cur = conn.execute(
                """
                UPDATE cc_confirmations
                SET status = ?, action_json = ?
                WHERE confirmation_id = ? AND task_id = ? AND status = 'pending'
                """,
                (new_status, json.dumps(safe_upd, ensure_ascii=True), confirmation_id, task_id),
            )
            if cur.rowcount != 1:
                conn.execute("ROLLBACK")
                return action, "already_claimed"
            conn.execute("COMMIT")
            return updated, "claimed"
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def cancel_pending_confirmations(
        self,
        task_id: str,
        *,
        actor: str,
        decided_at: datetime,
    ) -> list[ProposedAction]:
        """Atomically mark all pending confirmations for *task_id* as cancelled."""
        cancelled: list[ProposedAction] = []
        conn = self._connect()
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """
                SELECT confirmation_id, action_json
                FROM cc_confirmations
                WHERE task_id = ? AND status = 'pending'
                """,
                (task_id,),
            ).fetchall()
            for cid, action_json in rows:
                action = ProposedAction.model_validate_json(action_json)
                upd = action.model_copy(
                    update={
                        "status": "cancelled",
                        "decided_at": decided_at,
                        "decided_by": actor,
                    }
                )
                safe_upd = redact_secrets(upd.model_dump(mode="json"))
                safe_upd["decided_by"] = actor
                cur = conn.execute(
                    """
                    UPDATE cc_confirmations
                    SET status = 'cancelled', action_json = ?
                    WHERE confirmation_id = ? AND task_id = ? AND status = 'pending'
                    """,
                    (json.dumps(safe_upd, ensure_ascii=True), cid, task_id),
                )
                if cur.rowcount == 1:
                    cancelled.append(upd)
            conn.execute("COMMIT")
            return cancelled
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()
