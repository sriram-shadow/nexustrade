"""Bridge connecting News Trading to NexusTrade's existing LLMRouter & DPAPI config.

Reuses:
  - nexustrade.core.config.load_config (config/demo.yaml)
  - nexustrade.llm.router.LLMRouter (fast/deep channels, fallbacks, DPAPI keys)
  - nexustrade.committee.tracker (ProviderReliabilityTracker, Retry-After, 429)

Does NOT implement any parallel HTTP client or keyword fallback.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from nexustrade.committee.models import AgentCallStatus, CommitteeConfig, TokenUsage
from nexustrade.committee.tracker import (
    ProviderReliabilityTracker,
    classify_call_exception,
    extract_retry_after_seconds,
)
from nexustrade.core.config import NexusTradeConfig, load_config, resolve_committee_config
from nexustrade.llm.router import DEEP, FAST, LLMCompletionResult, LLMRouter

DEFAULT_CONFIG_PATH = Path("config/demo.yaml")


@dataclass(frozen=True)
class NewsLLMCallOutcome:
    """Structured result of a single routed LLM call (never raises on cooldown/429)."""

    ok: bool
    content: str = ""
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0
    status: str = "ok"  # "ok" | "deferred_cooldown" | "rate_limited" | "timeout" | "error"
    error: str | None = None
    retry_after_seconds: float | None = None
    cooldown_until: datetime | None = None


def load_news_llm_runtime(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> tuple[NexusTradeConfig | None, LLMRouter | None, CommitteeConfig]:
    """Load real NexusTrade LLMRouter and CommitteeConfig from config/demo.yaml.

    Gracefully returns ``(None, None, CommitteeConfig())`` if the YAML file is
    missing so callers fail closed / defer to pending_analysis instead of crashing.
    """
    path = Path(config_path)
    if not path.exists():
        return None, None, CommitteeConfig()
    cfg = load_config(path)
    router = LLMRouter(cfg.llm)
    comm_cfg = resolve_committee_config(cfg)
    return cfg, router, comm_cfg


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Already inside an event loop (e.g. FastAPI/pytest-asyncio); execute in a helper thread.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class NewsLLMBridge:
    """Non-blocking, cooldown-aware wrapper around the shared NexusTrade LLMRouter."""

    def __init__(
        self,
        router: LLMRouter | None = None,
        *,
        config: NexusTradeConfig | None = None,
        tracker: ProviderReliabilityTracker | None = None,
        cooldown_threshold: int = 1,
        default_cooldown_seconds: float = 60.0,
        timeout_seconds: float = 20.0,
    ) -> None:
        self._router = router
        self._config = config
        self._tracker = tracker or ProviderReliabilityTracker(
            cooldown_threshold=cooldown_threshold,
            cooldown_seconds=default_cooldown_seconds,
        )
        self._default_cooldown_seconds = default_cooldown_seconds
        self._timeout_seconds = timeout_seconds

    @property
    def router(self) -> LLMRouter | None:
        return self._router

    @property
    def tracker(self) -> ProviderReliabilityTracker:
        return self._tracker

    @property
    def available(self) -> bool:
        return self._router is not None

    def model_for_channel(self, channel: str) -> tuple[str, str]:
        if self._router is None:
            return "unconfigured", "unconfigured"
        try:
            cfg = self._router.resolve_provider_config(channel=channel)
            return cfg.provider, cfg.model
        except Exception:
            if self._config is not None:
                c = self._config.llm.deep if channel == DEEP else self._config.llm.fast
                return c.provider, c.model
            return "configured_router", channel

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "router_configured": self._router is not None,
            "router_health": self._router.health_snapshot() if self._router is not None else {},
            "tracker_snapshots": {
                k: v.model_dump(mode="json") for k, v in self._tracker.snapshots().items()
            },
        }

    async def acomplete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        channel: str = FAST,
        model_override: str | None = None,
        allow_fallback: bool = True,
        temperature: float = 0.1,
    ) -> NewsLLMCallOutcome:
        """Execute a single non-blocking completion through LLMRouter with cooldown checks."""
        if self._router is None:
            return NewsLLMCallOutcome(
                ok=False,
                provider="unconfigured",
                model="unconfigured",
                status="deferred_cooldown",
                error="LLMRouter not configured; event kept pending_analysis.",
            )

        provider, default_model = self.model_for_channel(channel)
        model = model_override or default_model
        in_cd, cd_until = self._tracker.is_in_cooldown(provider, model)
        if in_cd and not allow_fallback:
            return NewsLLMCallOutcome(
                ok=False,
                provider=provider,
                model=model,
                status="deferred_cooldown",
                error=f"In cooldown until {cd_until.isoformat() if cd_until else 'unknown'}",
                cooldown_until=cd_until,
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        overrides: dict[str, Any] = {"temperature": temperature}
        if model_override:
            overrides["model"] = model_override

        try:
            res: LLMCompletionResult = await asyncio.wait_for(
                self._router.complete_with_metadata(
                    messages,
                    channel=channel,
                    agent_overrides=overrides,
                    allow_fallback=allow_fallback,
                ),
                timeout=self._timeout_seconds,
            )
            self._tracker.record_success(
                res.provider,
                res.model,
                latency_ms=res.latency_ms,
                usage=TokenUsage(
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                    total_tokens=res.total_tokens,
                    usage_available=res.usage_available,
                ),
            )
            return NewsLLMCallOutcome(
                ok=True,
                content=res.content,
                provider=res.provider,
                model=res.model,
                latency_ms=round(res.latency_ms, 2),
                status="ok",
            )
        except Exception as exc:
            call_status = classify_call_exception(exc)
            ra_s = extract_retry_after_seconds(exc)
            cd_s = ra_s if (ra_s is not None and ra_s > 0.0) else self._default_cooldown_seconds
            self._tracker.record_failure(
                provider,
                model,
                status=call_status,
                retry_after_seconds=cd_s if call_status == AgentCallStatus.RATE_LIMITED else None,
            )
            if call_status == AgentCallStatus.RATE_LIMITED:
                st = "rate_limited"
                cd_until_new = datetime.now(UTC) + timedelta(seconds=cd_s)
            elif call_status == AgentCallStatus.TIMEOUT:
                st = "timeout"
                cd_until_new = datetime.now(UTC) + timedelta(seconds=min(cd_s, 60.0))
            else:
                st = "error"
                cd_until_new = None
            return NewsLLMCallOutcome(
                ok=False,
                provider=provider,
                model=model,
                status=st,
                error=f"{type(exc).__name__}: {exc}",
                retry_after_seconds=ra_s,
                cooldown_until=cd_until_new,
            )

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        channel: str = FAST,
        model_override: str | None = None,
        allow_fallback: bool = True,
        temperature: float = 0.1,
    ) -> NewsLLMCallOutcome:
        return _run_coro_sync(
            self.acomplete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                channel=channel,
                model_override=model_override,
                allow_fallback=allow_fallback,
                temperature=temperature,
            )
        )


def default_news_llm_bridge(config_path: str | Path = DEFAULT_CONFIG_PATH) -> NewsLLMBridge:
    cfg, router, _ = load_news_llm_runtime(config_path)
    return NewsLLMBridge(router=router, config=cfg)
