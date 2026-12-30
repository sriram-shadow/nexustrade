"""LLM Router — channel-based routing to different LLM providers.

Routes requests to fast/deep/vision channels based on the calling context.
Uses LiteLLM for the actual API calls, with fallback chains on failure.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from nexustrade.core.config import LLMConfig, LLMProviderConfig

logger = logging.getLogger(__name__)

# Channel types
FAST = "fast"
DEEP = "deep"
VISION = "vision"


@dataclass(frozen=True)
class LLMCompletionResult:
    """Structured LLM completion including actual latency and reported token usage."""

    content: str
    provider: str
    model: str
    channel: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    usage_available: bool = False
    used_fallback: bool = False


def _extract_usage_counts(response: Any) -> tuple[int | None, int | None, int | None, bool]:
    """Read actual token counts reported by provider/LiteLLM without estimating."""
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return None, None, None, False

    def _get_int(field: str, alt: str | None = None) -> int | None:
        val = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
        if val is None and alt is not None:
            val = usage.get(alt) if isinstance(usage, dict) else getattr(usage, alt, None)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        iv = int(val)
        return iv if iv >= 0 else None

    inp = _get_int("prompt_tokens", "input_tokens")
    out = _get_int("completion_tokens", "output_tokens")
    tot = _get_int("total_tokens")
    if tot is None and inp is not None and out is not None:
        tot = inp + out
    available = any(v is not None for v in (inp, out, tot))
    return inp, out, tot, available


class LLMRouter:
    """Routes LLM requests to the appropriate provider based on channel.

    Channels:
        - fast: Quick analysis, simple tasks (Ollama/local models)
        - deep: Complex reasoning, synthesis (Claude/GPT-4)
        - vision: Chart and image analysis (vision-capable models)

    Supports per-agent overrides and fallback chains.
    """

    def __init__(
        self,
        config: LLMConfig,
        named_providers: Mapping[str, LLMProviderConfig] | None = None,
        *,
        failure_threshold: int = 2,
        cooldown_seconds: float = 30.0,
        request_timeout_seconds: float | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        raw_timeout = (
            request_timeout_seconds
            if request_timeout_seconds is not None
            else getattr(config, "request_timeout_seconds", 60.0)
        )
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or not math.isfinite(raw_timeout)
            or raw_timeout <= 0
        ):
            raise ValueError("request_timeout_seconds must be finite and positive")
        self._request_timeout_seconds = float(raw_timeout)
        self._config = config
        self._channels: dict[str, LLMProviderConfig] = {
            FAST: config.fast,
            DEEP: config.deep,
        }
        if config.vision:
            self._channels[VISION] = config.vision
        self._fallbacks = list(config.fallbacks)
        self._named_providers: dict[str, LLMProviderConfig] = {
            k.strip().lower(): v for k, v in (named_providers or {}).items()
        }
        self._litellm_available = self._check_litellm()
        self._failure_threshold = max(1, int(failure_threshold))
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock
        self._provider_failures: dict[str, int] = {}
        self._cooldown_until: dict[str, float] = {}
        self._last_errors: dict[str, str] = {}

    def _endpoint_key(self, provider: str, model: str) -> str:
        return f"{provider.strip().lower()}:{model.strip()}"

    def _is_cooling_down(self, key: str) -> bool:
        until = self._cooldown_until.get(key)
        if until is None:
            return False
        if self._clock() < until:
            return True
        self._cooldown_until.pop(key, None)
        self._provider_failures[key] = 0
        return False

    def _record_provider_success(self, key: str) -> None:
        self._provider_failures[key] = 0
        self._cooldown_until.pop(key, None)
        self._last_errors.pop(key, None)

    def _record_provider_failure(self, key: str, error: Exception) -> None:
        count = self._provider_failures.get(key, 0) + 1
        self._provider_failures[key] = count
        self._last_errors[key] = type(error).__name__
        if self._cooldown_seconds > 0 and count >= self._failure_threshold:
            self._cooldown_until[key] = self._clock() + self._cooldown_seconds

    def health_snapshot(self) -> dict[str, dict[str, Any]]:
        """Return per-provider:model cooldown & failure state without secrets."""
        now = self._clock()
        keys = set(self._provider_failures) | set(self._cooldown_until) | set(self._last_errors)
        out: dict[str, dict[str, Any]] = {}
        for key in sorted(keys):
            until = self._cooldown_until.get(key)
            remaining = max(0.0, until - now) if until is not None else 0.0
            out[key] = {
                "status": "cooldown"
                if remaining > 0
                else ("degraded" if self._provider_failures.get(key, 0) > 0 else "healthy"),
                "consecutive_failures": self._provider_failures.get(key, 0),
                "cooldown_remaining_seconds": round(remaining, 2),
                "last_error": self._last_errors.get(key),
            }
        return out

    def resolve_provider_config(
        self,
        *,
        channel: str = FAST,
        provider: str | None = None,
        model: str | None = None,
    ) -> LLMProviderConfig:
        """Select a genuinely configured provider endpoint/credentials or raise.

        Never silently substitutes another provider when an explicit provider
        name is requested but not configured.
        """
        if not provider or not provider.strip():
            return self._channels.get(channel) or self._channels[FAST]

        target = provider.strip().lower()
        candidates: list[LLMProviderConfig] = []

        ch_cfg = self._channels.get(channel)
        if ch_cfg is not None and ch_cfg.provider.strip().lower() == target:
            candidates.append(ch_cfg)

        for key, named_cfg in self._named_providers.items():
            if key == target or named_cfg.provider.strip().lower() == target:
                candidates.append(named_cfg)

        for cfg in self._channels.values():
            if cfg.provider.strip().lower() == target and cfg not in candidates:
                candidates.append(cfg)

        for fb in self._fallbacks:
            if fb.provider.strip().lower() == target and fb not in candidates:
                candidates.append(fb)

        if not candidates:
            configured = sorted(
                {c.provider for c in self._channels.values()}
                | {c.provider for c in self._fallbacks}
                | set(self._named_providers.keys())
            )
            raise ValueError(
                f"Requested LLM provider {provider!r} is not configured. "
                f"Configured providers: {configured}"
            )

        if model:
            for cand in candidates:
                if cand.model == model:
                    return cand
        return candidates[0]

    def _check_litellm(self) -> bool:
        try:
            import litellm  # noqa: F401
            return True
        except ImportError:
            logger.warning("LiteLLM not installed. LLM calls will use mock responses.")
            return False

    def _get_model_string(self, provider_config: LLMProviderConfig) -> str:
        """Build LiteLLM model string from provider config.

        LiteLLM format: "provider/model"
        (e.g., "ollama/llama3:8b", "anthropic/claude-sonnet-4-20250514")
        """
        provider = provider_config.provider
        model = provider_config.model

        if provider == "ollama":
            return f"ollama/{model}"
        elif provider == "anthropic":
            return model  # LiteLLM handles anthropic models natively
        elif provider == "openai":
            return model  # LiteLLM handles openai models natively
        elif provider in ("deepseek", "gemini", "groq"):
            return f"{provider}/{model}"
        return model

    async def complete(
        self,
        messages: list[dict[str, str]],
        channel: str = FAST,
        agent_overrides: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        provider: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Send a completion request and return response text (legacy compatible)."""
        res = await self.complete_with_metadata(
            messages,
            channel=channel,
            agent_overrides=agent_overrides,
            allow_fallback=allow_fallback,
            provider=provider,
            **kwargs,
        )
        return res.content

    async def complete_with_metadata(
        self,
        messages: list[dict[str, str]],
        channel: str = FAST,
        agent_overrides: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        provider: str | None = None,
        **kwargs: Any,
    ) -> LLMCompletionResult:
        """Send a completion request and capture actual latency & reported token usage."""
        req_model = str((agent_overrides or {}).get("model", "") or "")
        provider_config = self.resolve_provider_config(
            channel=channel, provider=provider, model=req_model or None
        )

        params = self._build_params(provider_config, agent_overrides, **kwargs)
        model_label = str(params.get("model", provider_config.model))
        primary_key = self._endpoint_key(provider_config.provider, model_label)
        started = time.perf_counter()

        if self._is_cooling_down(primary_key):
            logger.warning("Primary LLM (%s) is cooling down; skipping", primary_key)
            if not allow_fallback:
                raise RuntimeError(
                    f"Primary LLM provider '{provider_config.provider}' is cooling down for "
                    f"channel '{channel}'"
                )
        else:
            try:
                raw = await asyncio.wait_for(
                    self._call_llm_raw(params, messages),
                    timeout=self._request_timeout_seconds,
                )
                self._record_provider_success(primary_key)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return self._to_completion_result(
                    raw,
                    provider=provider_config.provider,
                    model=model_label,
                    channel=channel,
                    latency_ms=elapsed_ms,
                    used_fallback=False,
                )
            except Exception as e:
                self._record_provider_failure(primary_key, e)
                logger.warning((
                    "Primary LLM (%s/%s) failed: %s"
                ), provider_config.provider, channel, e)
                if not allow_fallback:
                    raise RuntimeError(
                        f"Primary LLM provider '{provider_config.provider}' failed for channel "
                        f"'{channel}': {e}"
                    ) from e

        for fallback_config in self._fallbacks:
            fb_params = self._build_params(
                fallback_config, agent_overrides, **kwargs
            )
            fb_model = str(fb_params.get("model", fallback_config.model))
            fb_key = self._endpoint_key(fallback_config.provider, fb_model)
            if self._is_cooling_down(fb_key):
                logger.warning("Fallback LLM (%s) is cooling down; skipping", fb_key)
                continue
            fb_start = time.perf_counter()
            try:
                raw = await asyncio.wait_for(
                    self._call_llm_raw(fb_params, messages),
                    timeout=self._request_timeout_seconds,
                )
                self._record_provider_success(fb_key)
                elapsed_ms = (time.perf_counter() - fb_start) * 1000.0
                return self._to_completion_result(
                    raw,
                    provider=fallback_config.provider,
                    model=fb_model,
                    channel=channel,
                    latency_ms=elapsed_ms,
                    used_fallback=True,
                )
            except Exception as e:
                self._record_provider_failure(fb_key, e)
                logger.warning((
                    "Fallback LLM (%s/%s) failed: %s"
                ), fallback_config.provider, fallback_config.model, e)

        raise RuntimeError(f"All LLM providers failed for channel '{channel}'")

    def _to_completion_result(
        self,
        raw: Any,
        *,
        provider: str,
        model: str,
        channel: str,
        latency_ms: float,
        used_fallback: bool,
    ) -> LLMCompletionResult:
        if isinstance(raw, LLMCompletionResult):
            return raw
        if isinstance(raw, str):
            return LLMCompletionResult(
                content=raw,
                provider=provider,
                model=model,
                channel=channel,
                latency_ms=latency_ms,
                used_fallback=used_fallback,
            )
        inp, out, tot, avail = _extract_usage_counts(raw)
        if isinstance(raw, dict):
            content = str(raw.get("content", raw.get("text", "")))
        elif hasattr(raw, "choices") and raw.choices:
            content = str(raw.choices[0].message.content or "")
        else:
            content = str(raw)
        return LLMCompletionResult(
            content=content,
            provider=provider,
            model=model,
            channel=channel,
            latency_ms=latency_ms,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=tot,
            usage_available=avail,
            used_fallback=used_fallback,
        )

    def _build_params(
        self,
        config: LLMProviderConfig,
        overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build LiteLLM call parameters."""
        params: dict[str, Any] = {
            "model": self._get_model_string(config),
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_tokens,
        }

        if config.api_key:
            params["api_key"] = config.api_key

        if config.base_url:
            params["api_base"] = config.base_url

        # Apply overrides (never overwrite provider credentials with wrong prefix)
        if overrides:
            clean_overrides = {k: v for k, v in overrides.items() if k != "provider"}
            params.update(clean_overrides)
            if "model" in clean_overrides and isinstance(clean_overrides["model"], str):
                raw_m = clean_overrides["model"].strip()
                if raw_m and "/" not in raw_m:
                    params["model"] = self._get_model_string(
                        config.model_copy(update={"model": raw_m})
                    )
        params.update(kwargs)

        return params

    async def _call_llm_raw(
        self, params: dict[str, Any], messages: list[dict[str, str]]
    ) -> Any:
        """Invoke LiteLLM preserving raw response object (with usage) when available."""
        if not self._litellm_available:
            return self._mock_response(messages)

        # If a test subclass/monkeypatch replaced _call_llm, respect it transparently.
        if type(self)._call_llm is not LLMRouter._call_llm:
            return await self._call_llm(params, messages)

        import litellm

        call_params = dict(params)
        call_params.setdefault("timeout", self._request_timeout_seconds)
        model = call_params.pop("model")
        return await asyncio.to_thread(
            litellm.completion,
            model=model,
            messages=messages,
            **call_params,
        )

    async def _call_llm(
        self, params: dict[str, Any], messages: list[dict[str, str]]
    ) -> str:
        """Make the actual LLM call via LiteLLM and return text content."""
        if not self._litellm_available:
            return self._mock_response(messages)

        import litellm

        call_params = dict(params)
        call_params.setdefault("timeout", self._request_timeout_seconds)
        model = call_params.pop("model")
        response = await asyncio.to_thread(
            litellm.completion,
            model=model,
            messages=messages,
            **call_params,
        )
        return response.choices[0].message.content

    def _mock_response(self, messages: list[dict[str, str]]) -> str:
        """Generate a mock response when LiteLLM is not available."""
        return (
            '{"direction": "hold", "confidence": 0.5,'
            ' "reasoning": "LLM not available — mock response"}'
        )

    def get_channel_config(self, channel: str) -> LLMProviderConfig | None:
        """Get the provider config for a channel."""
        return self._channels.get(channel)

    @property
    def available_channels(self) -> list[str]:
        return list(self._channels.keys())
