"""Atomic SQLite WAL store for the integrated paper evaluation coordinator."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexustrade.integrated_paper.models import (
    CapitalReservationRecord,
    IntegratedAuditEvent,
    IntegratedControlState,
    IntegratedCycleRunRecord,
    IntegratedPaperConfig,
    IntegratedPortfolioSnapshot,
    IntegratedProposalRecord,
    IntegratedProposalStatus,
    OriginType,
    ReservationStatus,
    RiskAssessmentRecord,
)

LATEST_SCHEMA_VERSION = 1


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class IntegratedPaperStore:
    """SQLite WAL store providing atomic reservations, claims, and append-only audits."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, isolation_level=None, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS int_schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
            applied = {
                int(r[0])
                for r in conn.execute("SELECT version FROM int_schema_migrations").fetchall()
            }
            if 1 not in applied:
                self._migration_v1(conn)
                conn.execute(
                    """
                    INSERT INTO int_schema_migrations (version, name, applied_at)
                    VALUES (?, ?, ?)
                    """,
                    (1, "integrated_baseline_v1", datetime.now(UTC).isoformat()),
                )

    def _migration_v1(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS int_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS int_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS int_reservations (
                reservation_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE NOT NULL,
                origin_type TEXT NOT NULL,
                origin_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                reserved_usd REAL NOT NULL,
                committed_usd REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS int_proposals (
                proposal_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE NOT NULL,
                origin_type TEXT NOT NULL,
                origin_id TEXT NOT NULL,
                event_id TEXT,
                thesis_id TEXT,
                underlying_order_id TEXT,
                reservation_id TEXT,
                symbol TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS int_risk_assessments (
                assessment_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                origin_type TEXT NOT NULL,
                origin_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS int_cycle_runs (
                cycle_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS int_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS int_audit_log (
                audit_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                origin_type TEXT,
                origin_id TEXT,
                idempotency_key TEXT UNIQUE,
                payload_json TEXT NOT NULL
            )
            """
        )

    def schema_version(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT MAX(version) FROM int_schema_migrations").fetchone()
            return int(row[0]) if row and row[0] is not None else 0
        finally:
            conn.close()

    def is_initialized(self) -> bool:
        conn = self._connect()
        try:
            row = conn.execute("SELECT 1 FROM int_state WHERE id = 1").fetchone()
            return row is not None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Config & state
    # ------------------------------------------------------------------

    def save_config(self, conn: sqlite3.Connection, cfg: IntegratedPaperConfig) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO int_config (id, payload_json) VALUES (1, ?)",
            (cfg.model_dump_json(),),
        )

    def load_config(self) -> IntegratedPaperConfig | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT payload_json FROM int_config WHERE id = 1").fetchone()
            return IntegratedPaperConfig.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    def save_state(self, conn: sqlite3.Connection, state: IntegratedControlState) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO int_state (id, payload_json) VALUES (1, ?)",
            (state.model_dump_json(),),
        )

    def load_state(self) -> IntegratedControlState | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT payload_json FROM int_state WHERE id = 1").fetchone()
            return IntegratedControlState.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Atomic capital reservations (race-free under BEGIN IMMEDIATE)
    # ------------------------------------------------------------------

    def try_reserve_capital(
        self,
        *,
        idempotency_key: str,
        origin_type: OriginType,
        origin_id: str,
        symbol: str,
        market: str,
        side: str,
        amount_usd: float,
        available_cash_usd: float,
        min_reserve_floor_usd: float = 0.0,
        event_id: str | None = None,
        thesis_id: str | None = None,
        expires_at: datetime | None = None,
        now: datetime | None = None,
        note: str = "",
    ) -> tuple[bool, CapitalReservationRecord | None, str | None]:
        """Atomically reserve capital for an origin bucket (sleeve or news_trading).

        Returns ``(created_or_existing_ok, record, error_reason)``.
        Uses ``BEGIN IMMEDIATE`` so concurrent callers serialize cleanly and cannot
        overspend the bucket's free cash above ``min_reserve_floor_usd``.
        """
        if amount_usd <= 0:
            return False, None, "invalid_reservation_amount"
        ts = _ensure_utc(now or datetime.now(UTC))
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT payload_json FROM int_reservations WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                rec = CapitalReservationRecord.model_validate_json(existing[0])
                return True, rec, "duplicate_idempotency_key"

            row = conn.execute(
                """
                SELECT COALESCE(SUM(reserved_usd), 0.0)
                FROM int_reservations
                WHERE origin_type = ? AND origin_id = ? AND status = ?
                """,
                (origin_type, origin_id, ReservationStatus.RESERVED.value),
            ).fetchone()
            already_reserved = float(row[0] or 0.0)
            spendable = available_cash_usd - already_reserved - min_reserve_floor_usd
            if amount_usd > spendable + 1e-6:
                return (
                    False,
                    None,
                    f"insufficient_unreserved_capital "
                    f"(need ${amount_usd:,.2f}, spendable ${max(spendable, 0.0):,.2f}, "
                    f"already_reserved ${already_reserved:,.2f})",
                )

            rec = CapitalReservationRecord(
                reservation_id=_new_id("res"),
                idempotency_key=idempotency_key,
                origin_type=origin_type,
                origin_id=origin_id,
                event_id=event_id,
                thesis_id=thesis_id,
                symbol=symbol.upper().strip(),
                market=market,
                side="buy" if side == "buy" else "sell",
                reserved_usd=round(amount_usd, 6),
                status=ReservationStatus.RESERVED,
                created_at=ts,
                updated_at=ts,
                expires_at=_ensure_utc(expires_at) if expires_at else None,
                note=note,
            )
            conn.execute(
                """
                INSERT INTO int_reservations (
                    reservation_id, idempotency_key, origin_type, origin_id, symbol,
                    reserved_usd, committed_usd, status, created_at, updated_at,
                    expires_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.reservation_id,
                    rec.idempotency_key,
                    rec.origin_type,
                    rec.origin_id,
                    rec.symbol,
                    rec.reserved_usd,
                    rec.committed_usd,
                    rec.status.value,
                    rec.created_at.isoformat(),
                    rec.updated_at.isoformat(),
                    rec.expires_at.isoformat() if rec.expires_at else None,
                    rec.model_dump_json(),
                ),
            )
            return True, rec, None

    def transition_reservation(
        self,
        reservation_id: str,
        new_status: ReservationStatus,
        *,
        allowed_from: tuple[ReservationStatus, ...] = (ReservationStatus.RESERVED,),
        order_id: str | None = None,
        committed_delta_usd: float = 0.0,
        reduce_reserved_by_usd: float = 0.0,
        now: datetime | None = None,
        note: str | None = None,
    ) -> CapitalReservationRecord | None:
        """Atomically transition a reservation only if its current status matches allowed_from."""
        ts = _ensure_utc(now or datetime.now(UTC))
        allowed_vals = [s.value for s in allowed_from]
        placeholders = ",".join("?" for _ in allowed_vals)
        with self.transaction() as conn:
            row = conn.execute(
                f"SELECT payload_json FROM int_reservations "
                f"WHERE reservation_id = ? AND status IN ({placeholders})",
                (reservation_id, *allowed_vals),
            ).fetchone()
            if row is None:
                return None
            rec = CapitalReservationRecord.model_validate_json(row[0])
            if order_id is not None:
                rec.order_id = order_id
            if committed_delta_usd > 0:
                rec.committed_usd = round(rec.committed_usd + committed_delta_usd, 6)
            if reduce_reserved_by_usd > 0:
                rec.reserved_usd = max(round(rec.reserved_usd - reduce_reserved_by_usd, 6), 0.0)
            if new_status in (ReservationStatus.RELEASED, ReservationStatus.CANCELLED):
                rec.reserved_usd = 0.0
            if new_status == ReservationStatus.COMMITTED:
                rec.reserved_usd = 0.0
            rec.status = new_status
            rec.updated_at = ts
            if note is not None:
                rec.note = note
            cur = conn.execute(
                f"""
                UPDATE int_reservations
                SET reserved_usd = ?, committed_usd = ?, status = ?,
                    updated_at = ?, payload_json = ?
                WHERE reservation_id = ? AND status IN ({placeholders})
                """,
                (
                    rec.reserved_usd,
                    rec.committed_usd,
                    rec.status.value,
                    rec.updated_at.isoformat(),
                    rec.model_dump_json(),
                    reservation_id,
                    *allowed_vals,
                ),
            )
            if cur.rowcount != 1:
                return None
            return rec

    def recover_expired_reservations(self, *, now: datetime | None = None) -> int:
        """Release expired RESERVED holds so crashes never permanently strand capital."""
        ts = _ensure_utc(now or datetime.now(UTC))
        count = 0
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT reservation_id, payload_json
                FROM int_reservations
                WHERE status = ? AND expires_at IS NOT NULL AND expires_at <= ?
                """,
                (ReservationStatus.RESERVED.value, ts.isoformat()),
            ).fetchall()
            for res_id, payload in rows:
                rec = CapitalReservationRecord.model_validate_json(payload)
                rec.status = ReservationStatus.RELEASED
                rec.reserved_usd = 0.0
                rec.updated_at = ts
                rec.note = "Released automatically on expiration recovery."
                conn.execute(
                    """
                    UPDATE int_reservations
                    SET reserved_usd = 0.0, status = ?, updated_at = ?, payload_json = ?
                    WHERE reservation_id = ? AND status = ?
                    """,
                    (
                        ReservationStatus.RELEASED.value,
                        ts.isoformat(),
                        rec.model_dump_json(),
                        res_id,
                        ReservationStatus.RESERVED.value,
                    ),
                )
                count += 1
        return count

    def active_reserved_by_origin(self) -> dict[str, float]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT origin_id, COALESCE(SUM(reserved_usd), 0.0)
                FROM int_reservations
                WHERE status = ?
                GROUP BY origin_id
                """,
                (ReservationStatus.RESERVED.value,),
            ).fetchall()
            return {str(r[0]): round(float(r[1]), 6) for r in rows}
        finally:
            conn.close()

    def load_reservations(
        self, *, status: ReservationStatus | None = None
    ) -> list[CapitalReservationRecord]:
        conn = self._connect()
        try:
            if status is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM int_reservations WHERE status = ? "
                    "ORDER BY created_at DESC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM int_reservations ORDER BY created_at DESC"
                ).fetchall()
            return [CapitalReservationRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Proposals (atomic conditional approval claim)
    # ------------------------------------------------------------------

    def save_proposal(self, prop: IntegratedProposalRecord) -> bool:
        """Insert a proposal idempotently; returns True if inserted, False if duplicate."""
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO int_proposals (
                    proposal_id, idempotency_key, origin_type, origin_id, event_id,
                    thesis_id, underlying_order_id, reservation_id, symbol, status,
                    created_at, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prop.proposal_id,
                    prop.idempotency_key,
                    prop.origin_type,
                    prop.origin_id,
                    prop.event_id,
                    prop.thesis_id,
                    prop.underlying_order_id,
                    prop.reservation_id,
                    prop.symbol,
                    prop.status.value,
                    prop.created_at.isoformat(),
                    prop.updated_at.isoformat(),
                    prop.model_dump_json(),
                ),
            )
            return cur.rowcount == 1

    def update_proposal(self, prop: IntegratedProposalRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE int_proposals
                SET underlying_order_id = ?, reservation_id = ?, status = ?,
                    updated_at = ?, payload_json = ?
                WHERE proposal_id = ?
                """,
                (
                    prop.underlying_order_id,
                    prop.reservation_id,
                    prop.status.value,
                    prop.updated_at.isoformat(),
                    prop.model_dump_json(),
                    prop.proposal_id,
                ),
            )

    def claim_proposal_for_approval(
        self,
        proposal_id: str,
        approved_by: str,
        *,
        now: datetime | None = None,
    ) -> IntegratedProposalRecord | None:
        """Atomically claim a PENDING_APPROVAL proposal so two approvals cannot race."""
        ts = _ensure_utc(now or datetime.now(UTC))
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT payload_json FROM int_proposals WHERE proposal_id = ? AND status = ?",
                (proposal_id, IntegratedProposalStatus.PENDING_APPROVAL.value),
            ).fetchone()
            if row is None:
                return None
            prop = IntegratedProposalRecord.model_validate_json(row[0])
            prop.status = IntegratedProposalStatus.APPROVED
            prop.approved_by = approved_by
            prop.approved_at = ts
            prop.updated_at = ts
            cur = conn.execute(
                """
                UPDATE int_proposals
                SET status = ?, updated_at = ?, payload_json = ?
                WHERE proposal_id = ? AND status = ?
                """,
                (
                    IntegratedProposalStatus.APPROVED.value,
                    ts.isoformat(),
                    prop.model_dump_json(),
                    proposal_id,
                    IntegratedProposalStatus.PENDING_APPROVAL.value,
                ),
            )
            if cur.rowcount != 1:
                return None
            return prop

    def load_proposal(self, proposal_id: str) -> IntegratedProposalRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM int_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            return IntegratedProposalRecord.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    def load_proposals(
        self,
        *,
        status: IntegratedProposalStatus | None = None,
        limit: int = 500,
    ) -> list[IntegratedProposalRecord]:
        conn = self._connect()
        try:
            if status is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM int_proposals WHERE status = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (status.value, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM int_proposals ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [IntegratedProposalRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Risk assessments, cycle runs, snapshots & audit trail
    # ------------------------------------------------------------------

    def save_risk_assessment(self, rec: RiskAssessmentRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO int_risk_assessments (
                    assessment_id, timestamp, origin_type, origin_id, symbol, allowed, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.assessment_id,
                    rec.timestamp.isoformat(),
                    rec.origin_type,
                    rec.origin_id,
                    rec.symbol,
                    1 if rec.allowed else 0,
                    rec.model_dump_json(),
                ),
            )

    def load_risk_assessments(self, limit: int = 200) -> list[RiskAssessmentRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM int_risk_assessments ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [RiskAssessmentRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_cycle_run(self, rec: IntegratedCycleRunRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO int_cycle_runs (
                    cycle_id, started_at, status, payload_json
                ) VALUES (?, ?, ?, ?)
                """,
                (rec.cycle_id, rec.started_at.isoformat(), rec.status, rec.model_dump_json()),
            )

    def load_cycle_runs(self, limit: int = 100) -> list[IntegratedCycleRunRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM int_cycle_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [IntegratedCycleRunRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def recover_interrupted_cycles(self, *, now: datetime | None = None) -> int:
        """Mark stale in_progress cycles as failed after crash/restart."""
        ts = _ensure_utc(now or datetime.now(UTC))
        count = 0
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM int_cycle_runs WHERE status = 'in_progress'"
            ).fetchall()
            for (payload,) in rows:
                rec = IntegratedCycleRunRecord.model_validate_json(payload)
                rec.status = "failed"
                rec.completed_at = ts
                rec.error_message = "Interrupted prior to completion (recovered on startup)."
                conn.execute(
                    "UPDATE int_cycle_runs SET status = 'failed', payload_json = ? "
                    "WHERE cycle_id = ?",
                    (rec.model_dump_json(), rec.cycle_id),
                )
                count += 1
        return count

    def save_snapshot(self, snap: IntegratedPortfolioSnapshot) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO int_snapshots (snapshot_id, timestamp, payload_json)
                VALUES (?, ?, ?)
                """,
                (snap.snapshot_id, snap.timestamp.isoformat(), snap.model_dump_json()),
            )

    def load_snapshots(self, limit: int = 500) -> list[IntegratedPortfolioSnapshot]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM int_snapshots ORDER BY timestamp ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [IntegratedPortfolioSnapshot.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_audit(
        self,
        event: IntegratedAuditEvent,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> bool:
        def _do(c: sqlite3.Connection) -> bool:
            cur = c.execute(
                """
                INSERT OR IGNORE INTO int_audit_log (
                    audit_id, timestamp, event_type, severity, origin_type, origin_id,
                    idempotency_key, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.audit_id,
                    event.timestamp.isoformat(),
                    event.event_type,
                    event.severity,
                    event.origin_type,
                    event.origin_id,
                    event.idempotency_key,
                    event.model_dump_json(),
                ),
            )
            return cur.rowcount == 1

        if conn is not None:
            return _do(conn)
        with self.transaction() as c:
            return _do(c)

    def load_audit_log(self, limit: int = 300) -> list[IntegratedAuditEvent]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM int_audit_log ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [IntegratedAuditEvent.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def record_audit_event(
        self,
        event_type: str,
        message: str,
        *,
        severity: str = "info",
        origin_type: OriginType | None = None,
        origin_id: str | None = None,
        symbol: str | None = None,
        details: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        now: datetime | None = None,
    ) -> bool:
        return self.save_audit(
            IntegratedAuditEvent(
                audit_id=_new_id("iaud"),
                timestamp=_ensure_utc(now or datetime.now(UTC)),
                event_type=event_type,
                severity=severity,  # type: ignore[arg-type]
                origin_type=origin_type,
                origin_id=origin_id,
                symbol=symbol,
                message=message,
                details=details or {},
                idempotency_key=idempotency_key,
            )
        )

    def integrity_check(self) -> str:
        conn = self._connect()
        try:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            return str(row[0]) if row else "unknown"
        finally:
            conn.close()

    def export_summary_json(self) -> str:
        return json.dumps(
            {
                "schema_version": self.schema_version(),
                "initialized": self.is_initialized(),
                "reservations_active": len(
                    self.load_reservations(status=ReservationStatus.RESERVED)
                ),
                "proposals_pending": len(
                    self.load_proposals(status=IntegratedProposalStatus.PENDING_APPROVAL)
                ),
                "cycles_recorded": len(self.load_cycle_runs(limit=1000)),
                "audit_events": len(self.load_audit_log(limit=1000)),
            }
        )
