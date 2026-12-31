"""End-to-end Intelligence-Led News Trading orchestrator wiring all 5 layers.

Connects:
  1. All discovery adapters (Yahoo earnings/news, Google RSS, GDELT, NSE, BSE,
     SEC EDGAR 8-K, Federal Reserve / RBI central-bank RSS) via NewsMonitor
  2. Reaction measurement & outcome-aware analogues (EventReactionAnalyzer)
  3. Point-in-time market context (MarketContextBuilder)
  4. Atomic cooldown-aware analysis queue + AINewsIntelligenceEngine (LLMRouter)
  5. Selective Four-AI Committee review (NewsCommitteeReviewer)
  6. Supervised manual-approval proposal gate (NewsPaperTradingEngine)
  7. Post-event forecast evaluation & Brier calibration (reconcile_store_forecasts)
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.ai_intelligence import AINewsIntelligenceEngine
from nexustrade.news_trading.analyzer import EventReactionAnalyzer
from nexustrade.news_trading.committee_adapter import NewsCommitteeReviewer
from nexustrade.news_trading.forecast_eval import reconcile_store_forecasts
from nexustrade.news_trading.ingestion import (
    BSEAnnouncementsAdapter,
    CentralBankRSSAdapter,
    GDELTAdapter,
    GoogleNewsRSSAdapter,
    IngestionPipeline,
    NewsAdapter,
    NewsMonitor,
    NSEAnnouncementsAdapter,
    SECEdgarAdapter,
    YahooEarningsAdapter,
    YahooNewsAdapter,
    default_earnings_symbols,
    default_news_universe_symbols,
    default_rss_queries,
)
from nexustrade.news_trading.llm_bridge import (
    DEFAULT_CONFIG_PATH,
    NewsLLMBridge,
    load_news_llm_runtime,
)
from nexustrade.news_trading.market_context import (
    MarketContextBuilder,
    evaluate_confirmation_transition,
)
from nexustrade.news_trading.models import DataHealthReport, IntradayBarRecord
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.store import NewsTradingStore


def default_discovery_adapters() -> list[NewsAdapter]:
    """Return the complete isolated multi-source discovery adapter suite."""
    return [
        YahooEarningsAdapter(default_earnings_symbols(), limit_per_symbol=25),
        YahooNewsAdapter(default_news_universe_symbols()),
        GoogleNewsRSSAdapter(default_rss_queries(), timeout=10.0),
        GDELTAdapter(timeout=5.0),
        NSEAnnouncementsAdapter(timeout=8.0, max_items=40),
        BSEAnnouncementsAdapter(timeout=8.0, max_items=30),
        SECEdgarAdapter(max_per_symbol=5, timeout=8.0),
        CentralBankRSSAdapter(timeout=8.0, max_per_feed=20),
    ]


class NewsIntelligenceOrchestrator:
    """Connects discovery -> queue -> context -> AI thesis -> committee -> paper -> eval."""

    def __init__(
        self,
        store: NewsTradingStore,
        *,
        adapters: list[NewsAdapter] | None = None,
        bars_by_symbol: dict[str, list[OHLCV]] | None = None,
        intraday_by_symbol: dict[str, list[IntradayBarRecord]] | None = None,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        llm_bridge: NewsLLMBridge | None = None,
        committee_reviewer: NewsCommitteeReviewer | None = None,
        paper_engine: NewsPaperTradingEngine | None = None,
        enqueue_min_materiality: float = 0.55,
    ) -> None:
        self._store = store
        self._pipeline = IngestionPipeline(store, enqueue_min_materiality=enqueue_min_materiality)
        self._adapters = adapters if adapters is not None else default_discovery_adapters()
        self._monitor = NewsMonitor(self._pipeline, self._adapters)
        self._bars = bars_by_symbol or {}
        self._intraday = intraday_by_symbol or {}
        self._analyzer = EventReactionAnalyzer(self._bars, self._intraday)
        self._ctx_builder = MarketContextBuilder(self._bars, self._intraday)
        self._paper = paper_engine or NewsPaperTradingEngine(store)

        if llm_bridge is None or committee_reviewer is None:
            cfg, router, comm_cfg = load_news_llm_runtime(config_path)
            self._bridge = llm_bridge or NewsLLMBridge(router=router, config=cfg)
            self._committee = committee_reviewer or (
                NewsCommitteeReviewer(router, store=store, config=comm_cfg)
                if router is not None
                else None
            )
        else:
            self._bridge = llm_bridge
            self._committee = committee_reviewer

        self._intel = AINewsIntelligenceEngine(store=store, llm_bridge=self._bridge)

    def run_cycle(
        self,
        *,
        max_queue_items: int = 10,
        allow_paper_proposals: bool = False,
        default_qty: float = 1.0,
        worker_id: str = "orchestrator",
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Run one complete isolated cycle across all 5 architecture layers.

        Never places orders or enables live execution; ``allow_paper_proposals``
        defaults to ``False`` and still requires paused=False + committee approval
        + explicit operator manual approval.
        """
        as_of = (now_utc or datetime.now(UTC)).astimezone(UTC)
        # 1. Discovery (all configured adapters, isolated failures)
        health_reports: list[DataHealthReport] = self._monitor.run_once(
            enqueue_material_events=True
        )
        events = self._store.load_events(include_duplicates=False, ascending=True)

        # 2. Reactions (daily + optional archived intraday bars)
        rxns_updated = 0
        if self._bars:
            for ev in events:
                rxn = self._analyzer.analyze_event(ev)
                if rxn is not None:
                    self._store.save_reaction(rxn)
                    rxns_updated += 1
        rxns_by_event = {r.event_id: r for r in self._store.load_reactions()}

        # 3. Queue recovery + atomic claim + structured EventTradeThesis analysis
        has_market_data = bool(self._bars or self._intraday)
        queue_stats = self._intel.process_pending_queue(
            all_events=events,
            reactions_by_event=rxns_by_event,
            context_fn=lambda ev: (
                self._ctx_builder.build_context(
                    ev,
                    as_of=as_of,
                    all_events=events,
                    include_reaction_bar=True,
                )
                if has_market_data
                else None
            ),
            max_items=max_queue_items,
            worker_id=worker_id,
        )

        # 4. Explicit entry state machine:
        #    - ABSTAIN: no monitoring, no committee, no proposal
        #    - WAIT_FOR_CONFIRMATION: re-evaluate against fresh context; spawn NEW immutable
        #      child thesis (ENTER_NOW or ABSTAIN); never propose directly!
        #    - ENTER_NOW: eligible for fresh 4-AI committee review -> manual-approval proposal
        events_by_id = {e.event_id: e for e in events}
        stored_theses = self._store.load_event_theses(limit=max(50, max_queue_items * 4))
        children_of = {t.parent_thesis_id for t in stored_theses if t.parent_thesis_id}
        confirmation_stats = {
            "checked": 0,
            "confirmed_enter_now": 0,
            "invalidated_abstain": 0,
            "still_waiting_or_insufficient": 0,
        }
        if has_market_data:
            for th in list(stored_theses):
                if th.entry_recommendation != "WAIT_FOR_CONFIRMATION":
                    continue
                if th.thesis_id in children_of:
                    continue
                ev_wait = events_by_id.get(th.event_id)
                if ev_wait is None:
                    continue
                fresh_ctx = self._ctx_builder.build_context(
                    ev_wait,
                    as_of=as_of,
                    all_events=events,
                    include_reaction_bar=True,
                )
                chk = evaluate_confirmation_transition(ev_wait, th, fresh_ctx, now_utc=as_of)
                confirmation_stats["checked"] += 1
                if chk.outcome == "confirmed_enter_now" and chk.new_thesis is not None:
                    self._store.save_event_thesis(
                        chk.new_thesis,
                        evidence_snapshot={
                            "parent_thesis_id": th.thesis_id,
                            "transition_note": chk.new_thesis.confirmation_transition_note,
                            "market_ctx": fresh_ctx.model_dump(mode="json"),
                        },
                    )
                    confirmation_stats["confirmed_enter_now"] += 1
                    children_of.add(th.thesis_id)
                    stored_theses.insert(0, chk.new_thesis)
                elif chk.outcome == "invalidated_abstain" and chk.new_thesis is not None:
                    self._store.save_event_thesis(
                        chk.new_thesis,
                        evidence_snapshot={
                            "parent_thesis_id": th.thesis_id,
                            "invalidation_reasons": chk.reasons,
                            "market_ctx": fresh_ctx.model_dump(mode="json"),
                        },
                    )
                    confirmation_stats["invalidated_abstain"] += 1
                    children_of.add(th.thesis_id)
                else:
                    confirmation_stats["still_waiting_or_insufficient"] += 1

        # 5. Selective Four-AI Committee review on ENTER_NOW theses ONLY
        existing_reviews = {r.thesis_id for r in self._store.load_committee_reviews()}
        committee_stats = {"reviewed": 0, "approved_for_manual": 0, "rejected_or_abstained": 0}
        proposals_created = 0
        proposals_blocked = 0

        if self._committee is not None:
            for th in stored_theses:
                if th.entry_recommendation != "ENTER_NOW":
                    continue
                if th.thesis_id in existing_reviews or not self._committee.should_review(th):
                    continue
                ev_obj = events_by_id.get(th.event_id)
                if ev_obj is None:
                    continue
                review = self._committee.review_thesis(ev_obj, th)
                committee_stats["reviewed"] += 1
                if review.recommendation == "APPROVE_FOR_MANUAL_REVIEW":
                    committee_stats["approved_for_manual"] += 1
                    if allow_paper_proposals and th.market_context and th.market_context.price:
                        try:
                            ord_rec = self._paper.propose_from_thesis_and_review(
                                ev_obj,
                                th,
                                review,
                                qty=default_qty,
                                reference_price=th.market_context.price,
                                now_utc=as_of,
                            )
                            if ord_rec.status.value == "pending_approval":
                                proposals_created += 1
                            else:
                                proposals_blocked += 1
                        except (ValueError, PermissionError):
                            proposals_blocked += 1
                else:
                    committee_stats["rejected_or_abstained"] += 1

        # 6. Post-event forecast evaluation & Brier calibration
        eval_summary = reconcile_store_forecasts(self._store)
        return {
            "timestamp": as_of.isoformat(),
            "sources": [
                {
                    "source": h.source_name,
                    "status": h.status,
                    "fetched": h.items_fetched,
                    "inserted": h.items_inserted,
                    "deduped": h.duplicates_skipped,
                }
                for h in health_reports
            ],
            "unique_events": len(events),
            "reactions_updated": rxns_updated,
            "queue": queue_stats,
            "confirmation": confirmation_stats,
            "committee": committee_stats,
            "proposals_created": proposals_created,
            "proposals_blocked": proposals_blocked,
            "forecast_eval": eval_summary,
            "paper_reconcile": self._paper.reconcile_account(),
        }
