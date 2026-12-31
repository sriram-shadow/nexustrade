"""Isolated SQLite WAL store (Schema v2) for the NexusTrade News Trading System."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from nexustrade.news_trading.models import (
    AIEventAssessment,
    AIInferenceAuditRecord,
    AnalysisQueueStatus,
    CommitteeReviewRecord,
    DataHealthReport,
    EventReactionRecord,
    EventRevisionRecord,
    EventTradeThesis,
    ForecastEvaluationRecord,
    IntradayBarRecord,
    NewsBacktestSummary,
    NewsEventRecord,
    NewsPaperAuditEvent,
    NewsPaperOrderRecord,
    NewsPaperPositionRecord,
    NewsPaperState,
    PendingAnalysisItem,
    SourceReliabilityRecord,
)

LATEST_SCHEMA_VERSION = 3
_LA_TZ = ZoneInfo("America/Los_Angeles")


class NewsTradingStore:
    """Durable SQLite WAL store with atomic transactions, migrations, and audit trail."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._apply_migrations()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, isolation_level=None, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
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
                CREATE TABLE IF NOT EXISTS nt_schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL,
                    description TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_events (
                    event_id TEXT PRIMARY KEY,
                    content_hash TEXT UNIQUE NOT NULL,
                    dedup_group_id TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    category TEXT NOT NULL,
                    primary_market TEXT NOT NULL,
                    primary_symbol TEXT,
                    source_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_reactions (
                    reaction_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    measured_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    UNIQUE(event_id, symbol)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_ai_assessments (
                    assessment_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    tier_used TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_ai_audit (
                    audit_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    parsed_ok INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_data_health (
                    source_name TEXT PRIMARY KEY,
                    checked_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_backtest_runs (
                    run_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_paper_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_paper_orders (
                    order_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    proposed_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_paper_positions (
                    position_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nt_paper_audit (
                    audit_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def schema_version(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT MAX(version) FROM nt_schema_migrations").fetchone()
            return int(row[0]) if (row and row[0] is not None) else 0
        finally:
            conn.close()

    def _apply_migrations(self) -> None:
        now_iso = datetime.now(UTC).isoformat()
        if self.schema_version() < 2:
            self._apply_migration_v2(now_iso)
        if self.schema_version() < 3:
            self._apply_migration_v3(now_iso)

    def _apply_migration_v2(self, now_iso: str) -> None:
        if True:
            with self.transaction() as conn:
                cur_v = conn.execute("SELECT MAX(version) FROM nt_schema_migrations").fetchone()
                if cur_v and cur_v[0] is not None and int(cur_v[0]) >= 2:
                    return
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS nt_analysis_queue (
                        queue_id TEXT PRIMARY KEY,
                        event_id TEXT UNIQUE NOT NULL,
                        status TEXT NOT NULL,
                        priority REAL NOT NULL,
                        next_retry_at TEXT,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS nt_event_theses (
                        thesis_id TEXT PRIMARY KEY,
                        event_id TEXT NOT NULL,
                        entry_recommendation TEXT NOT NULL,
                        decision_timestamp TEXT NOT NULL,
                        evidence_snapshot_json TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS nt_committee_reviews (
                        review_id TEXT PRIMARY KEY,
                        event_id TEXT NOT NULL,
                        thesis_id TEXT NOT NULL,
                        recommendation TEXT NOT NULL,
                        reviewed_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS nt_forecast_evals (
                        eval_id TEXT PRIMARY KEY,
                        event_id TEXT NOT NULL,
                        thesis_id TEXT UNIQUE NOT NULL,
                        outcome_bucket TEXT NOT NULL,
                        evaluated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS nt_intraday_bars (
                        symbol TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        ts_utc TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        PRIMARY KEY (symbol, timeframe, ts_utc)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS nt_source_reliability (
                        source_name TEXT PRIMARY KEY,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS nt_event_revisions (
                        revision_id TEXT PRIMARY KEY,
                        original_event_id TEXT NOT NULL,
                        revised_event_id TEXT NOT NULL,
                        detected_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                # Backfill timestamp_precision and raw_published_at on existing rows
                # without deleting or altering published_at timestamps!
                rows = conn.execute(
                    "SELECT event_id, source_name, published_at, payload_json FROM nt_events"
                ).fetchall()
                rss_reclassified = 0
                for eid, sname, pub_iso, pj in rows:
                    data = json.loads(pj)
                    changed = False
                    if not data.get("raw_published_at"):
                        data["raw_published_at"] = pub_iso
                        changed = True
                    try:
                        dt = datetime.fromisoformat(str(pub_iso).replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=UTC)
                        dt_utc = dt.astimezone(UTC)
                    except ValueError:
                        dt_utc = None
                    if dt_utc is not None and not data.get("timestamp_precision"):
                        if (
                            sname == "google_news_rss"
                            and dt_utc.hour in (7, 8)
                            and dt_utc.minute == 0
                            and dt_utc.second == 0
                        ):
                            data["timestamp_precision"] = "date_only"
                            data["timestamp_quality"] = "date_only_ambiguous"
                            rss_reclassified += 1
                            changed = True
                        elif (
                            sname == "yahoo_earnings_dates"
                            and dt_utc.minute == 0
                            and dt_utc.second == 0
                        ):
                            data["timestamp_precision"] = "hour_approx"
                            changed = True
                        elif sname == "yahoo_ticker_news":
                            data["timestamp_precision"] = "minute_exact"
                            changed = True
                        else:
                            data["timestamp_precision"] = "minute_exact"
                            changed = True
                    if changed:
                        conn.execute(
                            "UPDATE nt_events SET payload_json = ? WHERE event_id = ?",
                            (json.dumps(data), eid),
                        )
                desc = (
                    "Schema v2: intelligence queue, structured theses, committee reviews, "
                    "forecast evals, intraday bars, source reliability, revisions, and "
                    f"timestamp precision backfill ({rss_reclassified} RSS 07/08 UTC -> date_only)."
                )
                conn.execute(
                    """
                    INSERT INTO nt_schema_migrations (version, applied_at, description)
                    VALUES (?, ?, ?)
                    """,
                    (2, now_iso, desc),
                )

    def _apply_migration_v3(self, now_iso: str) -> None:
        """Validate Google News RSS precision using DST-aware America/Los_Angeles midnight."""
        with self.transaction() as conn:
            cur_v = conn.execute("SELECT MAX(version) FROM nt_schema_migrations").fetchone()
            if cur_v and cur_v[0] is not None and int(cur_v[0]) >= 3:
                return
            rows = conn.execute(
                "SELECT event_id, published_at, payload_json FROM nt_events "
                "WHERE source_name = 'google_news_rss'"
            ).fetchall()
            restored_exact = 0
            confirmed_date_only = 0
            for eid, pub_iso, pj in rows:
                data = json.loads(pj)
                if not data.get("raw_published_at"):
                    data["raw_published_at"] = pub_iso
                try:
                    dt = datetime.fromisoformat(str(pub_iso).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=UTC)
                    local_la = dt.astimezone(_LA_TZ)
                except ValueError:
                    continue
                is_la_midnight = (
                    local_la.hour == 0 and local_la.minute == 0 and local_la.second == 0
                )
                if is_la_midnight:
                    data["timestamp_precision"] = "date_only"
                    data["timestamp_quality"] = "date_only_ambiguous"
                    confirmed_date_only += 1
                elif data.get("timestamp_precision") == "date_only":
                    data["timestamp_precision"] = "minute_exact"
                    data["timestamp_quality"] = "rss_pubdate_utc"
                    restored_exact += 1
                conn.execute(
                    "UPDATE nt_events SET payload_json = ? WHERE event_id = ?",
                    (json.dumps(data), eid),
                )
            desc = (
                "Schema v3: DST-aware America/Los_Angeles 00:00:00 validation for Google News RSS "
                f"(date_only={confirmed_date_only}, restored_exact={restored_exact}); "
                "raw timestamps preserved verbatim."
            )
            conn.execute(
                """
                INSERT INTO nt_schema_migrations (version, applied_at, description)
                VALUES (?, ?, ?)
                """,
                (LATEST_SCHEMA_VERSION, now_iso, desc),
            )

    def migration_history(self) -> list[dict[str, object]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT version, applied_at, description FROM nt_schema_migrations ORDER BY version"
            ).fetchall()
            return [{"version": int(r[0]), "applied_at": r[1], "description": r[2]} for r in rows]
        finally:
            conn.close()

    # -- Event ingestion, revisions & reliability --

    def insert_event_if_new(self, event: NewsEventRecord) -> bool:
        """Insert event if content_hash is new. Returns True if inserted, False if duplicate."""
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO nt_events
                    (event_id, content_hash, dedup_group_id, published_at, category,
                     primary_market, primary_symbol, source_name, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.content_hash,
                    event.dedup_group_id,
                    event.published_at.isoformat(),
                    event.category.value,
                    event.primary_market.value,
                    event.primary_symbol,
                    event.source_name,
                    event.model_dump_json(),
                ),
            )
            return cur.rowcount == 1

    def save_event_revision(self, revision: EventRevisionRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_event_revisions
                    (revision_id, original_event_id, revised_event_id, detected_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    revision.revision_id,
                    revision.original_event_id,
                    revision.revised_event_id,
                    revision.detected_at.isoformat(),
                    revision.model_dump_json(),
                ),
            )

    def load_event_revisions(self, event_id: str | None = None) -> list[EventRevisionRecord]:
        conn = self._connect()
        try:
            if event_id:
                rows = conn.execute(
                    "SELECT payload_json FROM nt_event_revisions "
                    "WHERE original_event_id = ? OR revised_event_id = ? ORDER BY detected_at DESC",
                    (event_id, event_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM nt_event_revisions ORDER BY detected_at DESC"
                ).fetchall()
            return [EventRevisionRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_source_reliability(self, rec: SourceReliabilityRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_source_reliability
                    (source_name, updated_at, payload_json)
                VALUES (?, ?, ?)
                """,
                (rec.source_name, rec.updated_at.isoformat(), rec.model_dump_json()),
            )

    def load_source_reliability(self) -> list[SourceReliabilityRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_source_reliability ORDER BY source_name ASC"
            ).fetchall()
            return [SourceReliabilityRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_events(
        self,
        *,
        limit: int | None = None,
        market: str | None = None,
        category: str | None = None,
        include_duplicates: bool = True,
        ascending: bool = False,
    ) -> list[NewsEventRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if market:
            clauses.append("primary_market = ?")
            params.append(market)
        if category:
            clauses.append("category = ?")
            params.append(category)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "ASC" if ascending else "DESC"
        lim = f"LIMIT {int(limit)}" if limit is not None else ""
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT payload_json FROM nt_events {where} ORDER BY published_at {order} {lim}",
                params,
            ).fetchall()
            items = [NewsEventRecord.model_validate_json(r[0]) for r in rows]
            if not include_duplicates:
                items = [e for e in items if not e.is_duplicate_alias]
            return items
        finally:
            conn.close()

    def load_event_by_id(self, event_id: str) -> NewsEventRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM nt_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            return NewsEventRecord.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    def load_events_in_group(self, dedup_group_id: str) -> list[NewsEventRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_events WHERE dedup_group_id = ?",
                (dedup_group_id,),
            ).fetchall()
            return [NewsEventRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # -- Intraday bar archive --

    def save_intraday_bars(self, bars: list[IntradayBarRecord]) -> int:
        if not bars:
            return 0
        with self.transaction() as conn:
            inserted = 0
            for bar in bars:
                cur = conn.execute(
                    """
                    INSERT OR REPLACE INTO nt_intraday_bars
                        (symbol, timeframe, ts_utc, payload_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        bar.symbol,
                        bar.timeframe,
                        bar.ts_utc.astimezone(UTC).isoformat(),
                        bar.model_dump_json(),
                    ),
                )
                if cur.rowcount >= 1:
                    inserted += 1
            return inserted

    def load_intraday_bars(
        self,
        symbol: str,
        *,
        timeframe: str | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> list[IntradayBarRecord]:
        clauses = ["symbol = ?"]
        params: list[object] = [symbol]
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        if start_utc:
            clauses.append("ts_utc >= ?")
            params.append(start_utc.astimezone(UTC).isoformat())
        if end_utc:
            clauses.append("ts_utc <= ?")
            params.append(end_utc.astimezone(UTC).isoformat())
        where = " AND ".join(clauses)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT payload_json FROM nt_intraday_bars WHERE {where} ORDER BY ts_utc ASC",
                params,
            ).fetchall()
            return [IntradayBarRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # -- Reactions --

    def save_reaction(self, reaction: EventReactionRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_reactions
                    (reaction_id, event_id, symbol, measured_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    reaction.reaction_id,
                    reaction.event_id,
                    reaction.symbol,
                    reaction.measured_at.isoformat(),
                    reaction.model_dump_json(),
                ),
            )

    def load_reactions(self) -> list[EventReactionRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_reactions ORDER BY measured_at DESC"
            ).fetchall()
            return [EventReactionRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # -- Non-blocking pending-analysis queue --

    def enqueue_analysis(self, item: PendingAnalysisItem) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO nt_analysis_queue
                    (queue_id, event_id, status, priority, next_retry_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.queue_id,
                    item.event_id,
                    item.status,
                    item.priority,
                    item.next_retry_at.isoformat() if item.next_retry_at else None,
                    item.updated_at.isoformat(),
                    item.model_dump_json(),
                ),
            )
            return cur.rowcount == 1

    def update_queue_item(self, item: PendingAnalysisItem) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE nt_analysis_queue
                SET status = ?, priority = ?, next_retry_at = ?, updated_at = ?, payload_json = ?
                WHERE queue_id = ?
                """,
                (
                    item.status,
                    item.priority,
                    item.next_retry_at.isoformat() if item.next_retry_at else None,
                    item.updated_at.isoformat(),
                    item.model_dump_json(),
                    item.queue_id,
                ),
            )

    def load_due_queue_items(
        self,
        *,
        now_utc: datetime | None = None,
        limit: int = 20,
        statuses: tuple[AnalysisQueueStatus, ...] = ("pending_analysis", "deferred_cooldown"),
    ) -> list[PendingAnalysisItem]:
        now = (now_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
        placeholders = ",".join("?" for _ in statuses)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"""
                SELECT payload_json FROM nt_analysis_queue
                WHERE status IN ({placeholders})
                  AND (next_retry_at IS NULL OR next_retry_at <= ?)
                ORDER BY priority DESC, updated_at ASC
                LIMIT ?
                """,
                (*statuses, now, int(limit)),
            ).fetchall()
            return [PendingAnalysisItem.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def recover_stale_in_progress(
        self,
        *,
        stale_after_seconds: float = 300.0,
        now_utc: datetime | None = None,
    ) -> dict[str, int]:
        """Safely recover queue items stranded ``in_progress`` after a crash.

        - If a completed non-error thesis already exists for ``event_id``, marks
          the queue row ``completed`` (preventing duplicate AI analysis).
        - Otherwise requeues as ``deferred_cooldown`` if attempts remain, or
          ``failed`` when exhausted, preserving ``attempts`` and audit error notes.
        """
        now = (now_utc or datetime.now(UTC)).astimezone(UTC)
        cutoff_iso = (now - timedelta(seconds=max(0.0, stale_after_seconds))).isoformat()
        stats = {"recovered_to_deferred": 0, "marked_completed": 0, "marked_failed": 0}
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT queue_id, event_id, payload_json FROM nt_analysis_queue
                WHERE status = 'in_progress' AND updated_at <= ?
                """,
                (cutoff_iso,),
            ).fetchall()
            for qid, eid, pj in rows:
                item = PendingAnalysisItem.model_validate_json(pj)
                existing_th = conn.execute(
                    "SELECT payload_json FROM nt_event_theses "
                    "WHERE event_id = ? ORDER BY decision_timestamp DESC LIMIT 1",
                    (eid,),
                ).fetchone()
                has_done = False
                if existing_th is not None:
                    try:
                        th_data = json.loads(existing_th[0])
                        has_done = (
                            th_data.get("error") is None
                            and th_data.get("tier_used") != "tier0_triage"
                        )
                    except (ValueError, TypeError):
                        has_done = False
                if has_done:
                    upd: dict[str, Any] = {
                        "status": "completed",
                        "worker_id": None,
                        "claimed_at": None,
                        "next_retry_at": None,
                        "updated_at": now,
                        "last_error": "recovered_stale_in_progress: completed thesis found",
                    }
                    stats["marked_completed"] += 1
                elif item.attempts < item.max_attempts:
                    upd = {
                        "status": "deferred_cooldown",
                        "worker_id": None,
                        "claimed_at": None,
                        "next_retry_at": now,
                        "updated_at": now,
                        "last_error": (
                            f"recovered_stale_in_progress (prev_worker={item.worker_id})"
                        ),
                    }
                    stats["recovered_to_deferred"] += 1
                else:
                    upd = {
                        "status": "failed",
                        "worker_id": None,
                        "claimed_at": None,
                        "next_retry_at": None,
                        "updated_at": now,
                        "last_error": "recovered_stale_in_progress: max_attempts exhausted",
                    }
                    stats["marked_failed"] += 1
                new_item = item.model_copy(update=upd)
                conn.execute(
                    """
                    UPDATE nt_analysis_queue
                    SET status = ?, next_retry_at = ?, updated_at = ?, payload_json = ?
                    WHERE queue_id = ? AND status = 'in_progress'
                    """,
                    (
                        new_item.status,
                        new_item.next_retry_at.isoformat() if new_item.next_retry_at else None,
                        new_item.updated_at.isoformat(),
                        new_item.model_dump_json(),
                        qid,
                    ),
                )
        return stats

    def claim_next_due_item(
        self,
        worker_id: str,
        *,
        now_utc: datetime | None = None,
        stale_after_seconds: float | None = 300.0,
    ) -> PendingAnalysisItem | None:
        """Atomically claim one due queue item so concurrent workers never collide."""
        now = (now_utc or datetime.now(UTC)).astimezone(UTC)
        if stale_after_seconds is not None:
            self.recover_stale_in_progress(stale_after_seconds=stale_after_seconds, now_utc=now)
        now_iso = now.isoformat()
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT queue_id, payload_json FROM nt_analysis_queue
                WHERE status IN ('pending_analysis', 'deferred_cooldown')
                  AND (next_retry_at IS NULL OR next_retry_at <= ?)
                ORDER BY priority DESC, updated_at ASC
                LIMIT 1
                """,
                (now_iso,),
            ).fetchone()
            if row is None:
                return None
            qid, pj = row
            item = PendingAnalysisItem.model_validate_json(pj)
            claimed = item.model_copy(
                update={
                    "status": "in_progress",
                    "attempts": item.attempts + 1,
                    "worker_id": worker_id,
                    "claimed_at": now,
                    "updated_at": now,
                }
            )
            cur = conn.execute(
                """
                UPDATE nt_analysis_queue
                SET status = 'in_progress', updated_at = ?, payload_json = ?
                WHERE queue_id = ? AND status IN ('pending_analysis', 'deferred_cooldown')
                """,
                (now_iso, claimed.model_dump_json(), qid),
            )
            return claimed if cur.rowcount == 1 else None

    def load_queue_items(self, limit: int = 200) -> list[PendingAnalysisItem]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_analysis_queue "
                "ORDER BY priority DESC, updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [PendingAnalysisItem.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # -- Structured event theses, committee reviews & forecast evals --

    def save_event_thesis(
        self,
        thesis: EventTradeThesis,
        *,
        evidence_snapshot: Mapping[str, Any] | None = None,
    ) -> None:
        snap_json = json.dumps(dict(evidence_snapshot or {}), sort_keys=True, default=str)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_event_theses
                    (thesis_id, event_id, entry_recommendation, decision_timestamp,
                     evidence_snapshot_json, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    thesis.thesis_id,
                    thesis.event_id,
                    thesis.entry_recommendation,
                    thesis.decision_timestamp.isoformat(),
                    snap_json,
                    thesis.model_dump_json(),
                ),
            )

    def load_event_theses(self, limit: int = 200) -> list[EventTradeThesis]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_event_theses ORDER BY decision_timestamp DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [EventTradeThesis.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_thesis_snapshot(self, thesis_id: str) -> dict[str, object] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT evidence_snapshot_json FROM nt_event_theses WHERE thesis_id = ?",
                (thesis_id,),
            ).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            conn.close()

    def save_committee_review(self, review: CommitteeReviewRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_committee_reviews
                    (review_id, event_id, thesis_id, recommendation, reviewed_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    review.review_id,
                    review.event_id,
                    review.thesis_id,
                    review.recommendation,
                    review.reviewed_at.isoformat(),
                    review.model_dump_json(),
                ),
            )

    def load_committee_reviews(self, limit: int = 200) -> list[CommitteeReviewRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_committee_reviews ORDER BY reviewed_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [CommitteeReviewRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_forecast_eval(self, record: ForecastEvaluationRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_forecast_evals
                    (eval_id, event_id, thesis_id, outcome_bucket, evaluated_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.eval_id,
                    record.event_id,
                    record.thesis_id,
                    record.outcome_bucket,
                    record.evaluated_at.isoformat(),
                    record.model_dump_json(),
                ),
            )

    def load_forecast_evals(self, limit: int = 500) -> list[ForecastEvaluationRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_forecast_evals ORDER BY evaluated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [ForecastEvaluationRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # -- Legacy AI assessments, audit, health & backtest runs --

    def save_ai_assessment(self, assessment: AIEventAssessment) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_ai_assessments
                    (assessment_id, event_id, tier_used, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    assessment.assessment_id,
                    assessment.event_id,
                    assessment.tier_used,
                    assessment.created_at.isoformat(),
                    assessment.model_dump_json(),
                ),
            )

    def load_ai_assessments(self) -> list[AIEventAssessment]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_ai_assessments ORDER BY created_at DESC"
            ).fetchall()
            return [AIEventAssessment.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_ai_audit(self, record: AIInferenceAuditRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO nt_ai_audit
                    (audit_id, event_id, timestamp, tier, parsed_ok, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.audit_id,
                    record.event_id,
                    record.timestamp.isoformat(),
                    record.tier,
                    1 if record.parsed_ok else 0,
                    record.model_dump_json(),
                ),
            )

    def load_ai_audit(self, limit: int = 200) -> list[AIInferenceAuditRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_ai_audit ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [AIInferenceAuditRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_data_health(self, report: DataHealthReport) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_data_health (source_name, checked_at, payload_json)
                VALUES (?, ?, ?)
                """,
                (report.source_name, report.checked_at.isoformat(), report.model_dump_json()),
            )

    def load_data_health(self) -> list[DataHealthReport]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_data_health ORDER BY source_name ASC"
            ).fetchall()
            return [DataHealthReport.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_backtest_run(
        self, run_id: str, created_at_iso: str, summary: NewsBacktestSummary
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nt_backtest_runs (run_id, label, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (run_id, summary.label, created_at_iso, summary.model_dump_json()),
            )

    def load_backtest_runs(self) -> list[NewsBacktestSummary]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_backtest_runs ORDER BY created_at DESC"
            ).fetchall()
            return [NewsBacktestSummary.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # -- Paper trading persistence --

    def save_paper_state(self, conn: sqlite3.Connection, state: NewsPaperState) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO nt_paper_state (id, payload_json) VALUES (1, ?)",
            (state.model_dump_json(),),
        )

    def load_paper_state(self) -> NewsPaperState | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT payload_json FROM nt_paper_state WHERE id = 1").fetchone()
            return NewsPaperState.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    def save_paper_order(self, conn: sqlite3.Connection, order: NewsPaperOrderRecord) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO nt_paper_orders
                (order_id, event_id, status, proposed_at, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                order.order_id,
                order.event_id,
                order.status.value,
                order.proposed_at.isoformat(),
                order.model_dump_json(),
            ),
        )

    def load_paper_orders(self) -> list[NewsPaperOrderRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_paper_orders ORDER BY proposed_at DESC"
            ).fetchall()
            return [NewsPaperOrderRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_paper_position(self, conn: sqlite3.Connection, pos: NewsPaperPositionRecord) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO nt_paper_positions
                (position_id, event_id, symbol, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (pos.position_id, pos.event_id, pos.symbol, pos.model_dump_json()),
        )

    def delete_paper_position(self, conn: sqlite3.Connection, position_id: str) -> None:
        conn.execute("DELETE FROM nt_paper_positions WHERE position_id = ?", (position_id,))

    def load_paper_positions(self) -> list[NewsPaperPositionRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_paper_positions ORDER BY rowid DESC"
            ).fetchall()
            return [NewsPaperPositionRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def save_paper_audit(self, conn: sqlite3.Connection, event: NewsPaperAuditEvent) -> None:
        conn.execute(
            """
            INSERT INTO nt_paper_audit (audit_id, timestamp, event_type, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                event.audit_id,
                event.timestamp.isoformat(),
                event.event_type,
                event.model_dump_json(),
            ),
        )

    def load_paper_audit(self, limit: int = 300) -> list[NewsPaperAuditEvent]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM nt_paper_audit ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [NewsPaperAuditEvent.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()
