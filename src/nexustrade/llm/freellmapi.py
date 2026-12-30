"""FreeLLMAPI Desktop lifecycle manager & authenticated readiness probing.

Safety and reliability guarantees:
- Reuses an already running FreeLLMAPI instance (never terminates unowned PIDs).
- Records explicit process ownership (PID, exe path, create time) when NexusTrade
  launches FreeLLMAPI itself, and shuts down only that verified owned instance.
- Prevents duplicate launches via an in-process async lock plus OS lock file.
- Probes ``GET {base_url}/models`` using the securely retrieved Bearer token and
  strictly rejects HTML responses (such as FreeLLMAPI's SPA ``/health`` page).
- Never blocks NexusTrade startup if FreeLLMAPI is unavailable or unauthenticated.
- Never starts the NexusTrade paper-trading runtime.
- Never logs or returns secret API key values.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from nexustrade.llm.credentials import FREELLMAPI_KEY_NAME, resolve_api_key

logger = logging.getLogger(__name__)

DEFAULT_FREELLMAPI_BASE_URL = "http://127.0.0.1:31415/v1"
DEFAULT_FREELLMAPI_EXE_NAME = "FreeLLMAPI.exe"

# Status values shared with System Health.
STATUS_STARTING = "freellmapi_starting"
STATUS_CONNECTED = "connected"
STATUS_MODEL_AVAILABLE = "model_available"
STATUS_MODEL_UNAVAILABLE = "model_unavailable"
STATUS_AUTH_FAILURE = "auth_failure"
STATUS_PROVIDER_UNAVAILABLE = "provider_unavailable"
STATUS_FALLBACK_ACTIVE = "fallback_active"


def default_freellmapi_exe() -> Path:
    """Return the verified local FreeLLMAPI Desktop executable path."""
    override = os.environ.get("NEXUSTRADE_FREELLMAPI_EXE", "").strip()
    if override:
        return Path(override)
    local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app_data) / "Programs" / "freellmapi-desktop" / DEFAULT_FREELLMAPI_EXE_NAME


def default_ownership_path() -> Path:
    """Return the state file recording PID ownership for NexusTrade-launched instances."""
    local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app_data) / "NexusTrade" / "freellmapi_owner.json"


def _default_lock_path() -> Path:
    return default_ownership_path().with_suffix(".lock")


def is_freellmapi_url(base_url: str | None) -> bool:
    """Return True when ``base_url`` targets the local FreeLLMAPI gateway."""
    if not base_url:
        return False
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return host in {"127.0.0.1", "localhost"} and parsed.port == 31415


def normalize_model_candidates(model: str | None) -> set[str]:
    """Return acceptable ID forms for a LiteLLM/OpenAI model string."""
    if not model:
        return set()
    raw = model.strip()
    candidates = {raw, raw.lower()}
    if "/" in raw:
        tail = raw.split("/", 1)[1].strip()
        candidates.add(tail)
        candidates.add(tail.lower())
    return {c for c in candidates if c}


@dataclass(frozen=True)
class FreeLLMAPIProbeResult:
    """Non-secret readiness probe result against ``GET /v1/models``."""

    status: str
    base_url: str
    authenticated: bool
    reachable: bool
    model_requested: str | None = None
    model_available: bool | None = None
    model_count: int = 0
    model_ids_sample: list[str] = field(default_factory=list)
    http_status: int | None = None
    key_source: str = "missing"
    detail: str = ""
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_model_ids(payload: Any) -> list[str] | None:
    """Return list of model IDs if payload matches OpenAI ``/v1/models`` JSON."""
    if not isinstance(payload, dict):
        return None
    items = payload.get("data")
    if not isinstance(items, list):
        return None
    ids: list[str] = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            ids.append(item["id"].strip())
    return ids


async def probe_freellmapi(
    *,
    base_url: str = DEFAULT_FREELLMAPI_BASE_URL,
    preferred_model: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 8.0,
) -> FreeLLMAPIProbeResult:
    """Probe ``GET {base_url}/models`` using the securely retrieved Bearer token.

    Explicitly rejects HTML responses (like ``/health`` returning the SPA page).
    """
    clean_base = base_url.rstrip("/")
    url = f"{clean_base}/models"

    env_present = bool(os.environ.get(FREELLMAPI_KEY_NAME, "").strip())
    resolved_key = resolve_api_key(FREELLMAPI_KEY_NAME, env_override=api_key)
    key_source = (
        "explicit"
        if (api_key and api_key.strip())
        else ("env" if env_present else ("dpapi" if resolved_key else "missing"))
    )

    headers: dict[str, str] = {"Accept": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.get(url, headers=headers)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    except httpx.TimeoutException:
        return FreeLLMAPIProbeResult(
            status=STATUS_PROVIDER_UNAVAILABLE,
            base_url=clean_base,
            authenticated=False,
            reachable=False,
            model_requested=preferred_model,
            key_source=key_source,
            detail="Timed out connecting to FreeLLMAPI /v1/models",
        )
    except httpx.HTTPError:
        return FreeLLMAPIProbeResult(
            status=STATUS_PROVIDER_UNAVAILABLE,
            base_url=clean_base,
            authenticated=False,
            reachable=False,
            model_requested=preferred_model,
            key_source=key_source,
            detail="Could not connect to FreeLLMAPI endpoint",
        )

    if resp.status_code in (401, 403):
        msg = (
            "FreeLLMAPI authentication key is missing. Run scripts/setup_freellmapi_key.ps1."
            if not resolved_key
            else "FreeLLMAPI rejected the configured Bearer token (HTTP "
            f"{resp.status_code})."
        )
        return FreeLLMAPIProbeResult(
            status=STATUS_AUTH_FAILURE,
            base_url=clean_base,
            authenticated=False,
            reachable=True,
            model_requested=preferred_model,
            http_status=resp.status_code,
            key_source=key_source,
            detail=msg,
            latency_ms=elapsed_ms,
        )

    if not resp.is_success:
        return FreeLLMAPIProbeResult(
            status=STATUS_PROVIDER_UNAVAILABLE,
            base_url=clean_base,
            authenticated=False,
            reachable=True,
            model_requested=preferred_model,
            http_status=resp.status_code,
            key_source=key_source,
            detail=f"FreeLLMAPI /v1/models returned HTTP {resp.status_code}",
            latency_ms=elapsed_ms,
        )

    headers_obj = getattr(resp, "headers", None) or {}
    content_type = str(headers_obj.get("content-type", "") or "").lower()
    raw_text = str(getattr(resp, "text", "") or "")
    if "html" in content_type or raw_text.lstrip().lower().startswith("<!doctype html"):
        return FreeLLMAPIProbeResult(
            status=STATUS_PROVIDER_UNAVAILABLE,
            base_url=clean_base,
            authenticated=False,
            reachable=True,
            model_requested=preferred_model,
            http_status=resp.status_code,
            key_source=key_source,
            detail="Endpoint returned HTML instead of JSON /v1/models payload",
            latency_ms=elapsed_ms,
        )

    try:
        model_ids = _extract_model_ids(resp.json())
    except Exception:
        model_ids = None

    if model_ids is None:
        return FreeLLMAPIProbeResult(
            status=STATUS_PROVIDER_UNAVAILABLE,
            base_url=clean_base,
            authenticated=False,
            reachable=True,
            model_requested=preferred_model,
            http_status=resp.status_code,
            key_source=key_source,
            detail="Endpoint returned unexpected JSON (missing 'data' model list)",
            latency_ms=elapsed_ms,
        )

    if preferred_model:
        wanted = normalize_model_candidates(preferred_model)
        found = any(
            bool(wanted & normalize_model_candidates(mid)) for mid in model_ids
        )
        return FreeLLMAPIProbeResult(
            status=STATUS_MODEL_AVAILABLE if found else STATUS_MODEL_UNAVAILABLE,
            base_url=clean_base,
            authenticated=True,
            reachable=True,
            model_requested=preferred_model,
            model_available=found,
            model_count=len(model_ids),
            model_ids_sample=model_ids[:20],
            http_status=resp.status_code,
            key_source=key_source,
            detail=(
                f"Authenticated; model '{preferred_model}' available ({len(model_ids)} models "
                "exposed)"
                if found
                else (
                    f"Authenticated, but model '{preferred_model}' was not found among "
                    f"{len(model_ids)} models"
                )
            ),
            latency_ms=elapsed_ms,
        )

    return FreeLLMAPIProbeResult(
        status=STATUS_CONNECTED,
        base_url=clean_base,
        authenticated=True,
        reachable=True,
        model_count=len(model_ids),
        model_ids_sample=model_ids[:20],
        http_status=resp.status_code,
        key_source=key_source,
        detail=f"Authenticated; {len(model_ids)} model(s) exposed",
        latency_ms=elapsed_ms,
    )


def _is_port_open(host: str, port: int, timeout: float = 0.75) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _find_running_freellmapi_pids(
    exe_name: str = DEFAULT_FREELLMAPI_EXE_NAME,
) -> list[dict[str, Any]]:
    """Inspect running FreeLLMAPI processes (PID + exe path + creation time only)."""
    if sys.platform != "win32":
        return []
    ps_cmd = (
        f"Get-CimInstance Win32_Process -Filter \"Name='{exe_name}'\" "
        "| Select-Object ProcessId, ExecutablePath, CreationDate "
        "| ConvertTo-Json -Compress"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=8,
        )
        raw = res.stdout.strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else [parsed]
        out: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("ProcessId"), int):
                out.append(
                    {
                        "pid": item["ProcessId"],
                        "exe_path": str(item.get("ExecutablePath") or ""),
                        "creation_date": str(item.get("CreationDate") or ""),
                    }
                )
        return out
    except Exception:
        return []


def _get_process_identity(pid: int) -> dict[str, Any] | None:
    """Fetch non-secret identity metadata for one PID to verify ownership before stopping."""
    if sys.platform != "win32":
        return None
    ps_cmd = (
        f"Get-CimInstance Win32_Process -Filter \"ProcessId={int(pid)}\" "
        "| Select-Object ProcessId, ExecutablePath, CreationDate "
        "| ConvertTo-Json -Compress"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=5,
        )
        raw = res.stdout.strip()
        if not raw:
            return None
        item = json.loads(raw)
        if not isinstance(item, dict) or item.get("ProcessId") != pid:
            return None
        return {
            "pid": item["ProcessId"],
            "exe_path": str(item.get("ExecutablePath") or ""),
            "creation_date": str(item.get("CreationDate") or ""),
        }
    except Exception:
        return None


def _terminate_pid_gracefully(pid: int, timeout_seconds: float = 5.0) -> bool:
    """Gracefully terminate a verified owned Windows PID."""
    if sys.platform != "win32":
        return False
    try:
        subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except Exception:
        pass
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if _get_process_identity(pid) is None:
            return True
        time.sleep(0.25)
    try:
        subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        pass
    return _get_process_identity(pid) is None


@dataclass
class FreeLLMAPIManagerState:
    status: str = STATUS_PROVIDER_UNAVAILABLE
    reused_existing: bool = False
    owned_by_nexustrade: bool = False
    pid: int | None = None
    exe_path: str | None = None
    last_probe: FreeLLMAPIProbeResult | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reused_existing": self.reused_existing,
            "owned_by_nexustrade": self.owned_by_nexustrade,
            "pid": self.pid,
            "exe_path": self.exe_path,
            "last_error": self.last_error,
            "last_probe": self.last_probe.to_dict() if self.last_probe else None,
        }


class FreeLLMAPIManager:
    """Coordinates detection, duplicate-safe startup, readiness, and owned shutdown."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_FREELLMAPI_BASE_URL,
        exe_path: Path | None = None,
        ownership_path: Path | None = None,
        startup_timeout_seconds: float = 20.0,
        poll_interval_seconds: float = 0.75,
        port_open_fn: Any = _is_port_open,
        find_pids_fn: Any = _find_running_freellmapi_pids,
        get_identity_fn: Any = _get_process_identity,
        launch_fn: Any = None,
        terminate_fn: Any = _terminate_pid_gracefully,
        probe_fn: Any = probe_freellmapi,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urlparse(self.base_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = int(parsed.port or 31415)
        self.exe_path = exe_path or default_freellmapi_exe()
        self.ownership_path = ownership_path or default_ownership_path()
        self.lock_path = self.ownership_path.with_suffix(".lock")
        self.startup_timeout_seconds = max(1.0, float(startup_timeout_seconds))
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))

        self._port_open = port_open_fn
        self._find_pids = find_pids_fn
        self._get_identity = get_identity_fn
        self._launch_fn = launch_fn
        self._terminate_fn = terminate_fn
        self._probe_fn = probe_fn
        self._async_lock = asyncio.Lock()
        self.state = FreeLLMAPIManagerState()

    def _save_ownership(self, pid: int, exe_path: str, creation_date: str) -> None:
        self.ownership_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "pid": int(pid),
            "exe_path": exe_path,
            "creation_date": creation_date,
            "owned_by_nexustrade": True,
            "started_at": datetime.now(UTC).isoformat(),
        }
        self.ownership_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    def _load_ownership(self) -> dict[str, Any] | None:
        if not self.ownership_path.exists():
            return None
        try:
            data = json.loads(self.ownership_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _clear_ownership(self) -> None:
        try:
            self.ownership_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _default_launch(self) -> int:
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        proc = subprocess.Popen([str(self.exe_path)], **kwargs)
        return int(proc.pid)

    async def ensure_running(
        self,
        *,
        preferred_model: str | None = None,
        allow_launch: bool = True,
    ) -> FreeLLMAPIManagerState:
        """Ensure FreeLLMAPI is running (reusing existing instance) and probe readiness.

        Never raises on unavailable/unauthenticated FreeLLMAPI so NexusTrade
        startup continues safely.
        """
        async with self._async_lock:
            # 1. Reuse if port is already accepting connections.
            if self._port_open(self.host, self.port):
                existing = self._find_pids()
                existing_pid = existing[0]["pid"] if existing else None
                probe = await self._probe_fn(
                    base_url=self.base_url, preferred_model=preferred_model
                )
                self.state = FreeLLMAPIManagerState(
                    status=probe.status,
                    reused_existing=True,
                    owned_by_nexustrade=False,
                    pid=existing_pid,
                    exe_path=existing[0]["exe_path"] if existing else None,
                    last_probe=probe,
                    last_error=None if probe.authenticated else probe.detail,
                )
                return self.state

            # 2. Prevent duplicate launch if FreeLLMAPI.exe is already starting.
            existing = self._find_pids()
            if existing:
                self.state = FreeLLMAPIManagerState(
                    status=STATUS_STARTING,
                    reused_existing=True,
                    owned_by_nexustrade=False,
                    pid=existing[0]["pid"],
                    exe_path=existing[0]["exe_path"],
                )
                probe = await self._wait_for_readiness(preferred_model)
                self.state.last_probe = probe
                self.state.status = probe.status if probe.reachable else STATUS_STARTING
                self.state.last_error = None if probe.authenticated else probe.detail
                return self.state

            if not allow_launch:
                self.state = FreeLLMAPIManagerState(
                    status=STATUS_PROVIDER_UNAVAILABLE,
                    last_error="FreeLLMAPI is not running and auto-launch is disabled.",
                )
                return self.state

            # 3. Verify executable exists before launching.
            if not self.exe_path.exists():
                self.state = FreeLLMAPIManagerState(
                    status=STATUS_PROVIDER_UNAVAILABLE,
                    last_error=f"FreeLLMAPI executable not found at {self.exe_path}",
                )
                return self.state

            # 4. Launch with OS lock-file guard to prevent cross-process duplicates.
            try:
                self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                if self.lock_path.exists():
                    age = time.time() - self.lock_path.stat().st_mtime
                    if age < self.startup_timeout_seconds + 5.0:
                        self.state = FreeLLMAPIManagerState(
                            status=STATUS_STARTING,
                            reused_existing=True,
                            owned_by_nexustrade=False,
                            last_error="Another FreeLLMAPI launch is already in progress.",
                        )
                        return self.state
                self.lock_path.write_text(str(os.getpid()), encoding="utf-8")
            except OSError as exc:
                self.state = FreeLLMAPIManagerState(
                    status=STATUS_PROVIDER_UNAVAILABLE,
                    last_error=f"Failed to acquire launch lock: {type(exc).__name__}",
                )
                return self.state

            try:
                launcher = self._launch_fn or self._default_launch
                pid = int(launcher())
                ident = self._get_identity(pid) or {}
                self._save_ownership(
                    pid=pid,
                    exe_path=ident.get("exe_path") or str(self.exe_path),
                    creation_date=ident.get("creation_date") or "",
                )
                self.state = FreeLLMAPIManagerState(
                    status=STATUS_STARTING,
                    reused_existing=False,
                    owned_by_nexustrade=True,
                    pid=pid,
                    exe_path=ident.get("exe_path") or str(self.exe_path),
                )
                probe = await self._wait_for_readiness(preferred_model)
                self.state.last_probe = probe
                self.state.status = probe.status if probe.reachable else STATUS_STARTING
                self.state.last_error = None if probe.authenticated else probe.detail
                return self.state
            except Exception as exc:
                self.state = FreeLLMAPIManagerState(
                    status=STATUS_PROVIDER_UNAVAILABLE,
                    last_error=f"Failed to launch FreeLLMAPI: {type(exc).__name__}: {exc}",
                )
                return self.state
            finally:
                try:
                    self.lock_path.unlink(missing_ok=True)
                except OSError:
                    pass

    async def _wait_for_readiness(
        self, preferred_model: str | None
    ) -> FreeLLMAPIProbeResult:
        deadline = time.monotonic() + self.startup_timeout_seconds
        last_probe = FreeLLMAPIProbeResult(
            status=STATUS_STARTING,
            base_url=self.base_url,
            authenticated=False,
            reachable=False,
            model_requested=preferred_model,
            detail="FreeLLMAPI is starting",
        )
        while time.monotonic() < deadline:
            if self._port_open(self.host, self.port):
                last_probe = await self._probe_fn(
                    base_url=self.base_url, preferred_model=preferred_model
                )
                # Auth failure or valid JSON means the server is up — stop polling.
                if last_probe.authenticated or last_probe.status == STATUS_AUTH_FAILURE:
                    return last_probe
                if last_probe.reachable and last_probe.http_status is not None:
                    return last_probe
            await asyncio.sleep(self.poll_interval_seconds)
        return last_probe

    async def shutdown(self) -> bool:
        """Gracefully shut down ONLY an instance launched and owned by NexusTrade."""
        async with self._async_lock:
            if not self.state.owned_by_nexustrade:
                return False
            record = self._load_ownership()
            if not record or not record.get("owned_by_nexustrade"):
                return False
            pid = record.get("pid")
            if not isinstance(pid, int) or pid != self.state.pid:
                return False

            live = self._get_identity(pid)
            if live is None:
                self._clear_ownership()
                self.state.owned_by_nexustrade = False
                return True

            expected_exe = str(record.get("exe_path") or "").lower()
            live_exe = str(live.get("exe_path") or "").lower()
            expected_created = str(record.get("creation_date") or "")
            live_created = str(live.get("creation_date") or "")

            # Refuse to kill if PID was reused by a different executable or process.
            if expected_exe and live_exe and expected_exe != live_exe:
                logger.warning("Refusing to stop PID %s: executable mismatch", pid)
                return False
            if expected_created and live_created and expected_created != live_created:
                logger.warning("Refusing to stop PID %s: process creation time mismatch", pid)
                return False

            stopped = bool(self._terminate_fn(pid))
            if stopped:
                self._clear_ownership()
                self.state.owned_by_nexustrade = False
                self.state.status = STATUS_PROVIDER_UNAVAILABLE
            return stopped
