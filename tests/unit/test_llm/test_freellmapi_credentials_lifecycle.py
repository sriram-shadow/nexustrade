"""Regression tests for Windows DPAPI credential storage and FreeLLMAPI lifecycle."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from nexustrade.llm import credentials as creds
from nexustrade.llm import freellmapi as fllm


# ----------------------------------------------------------------------
# Phase 2 — Windows DPAPI CurrentUser Credential Storage
# ----------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI test")
def test_dpapi_roundtrip_no_plaintext_on_disk_and_overwrite_guard(tmp_path: Path) -> None:
    store_path = tmp_path / "credentials.dpapi"
    secret = "test-super-secret-freellmapi-token-XYZ-98765"

    assert creds.get_credential("NEXUS__LLM__FAST__API_KEY", path=store_path) is None
    assert creds.has_credential("NEXUS__LLM__FAST__API_KEY", path=store_path) is False

    # Encrypt and store
    out = creds.set_credential("NEXUS__LLM__FAST__API_KEY", secret, path=store_path)
    assert out == store_path
    assert store_path.exists()

    # Ciphertext on disk MUST NOT contain plaintext secret!
    raw_bytes = store_path.read_bytes()
    assert secret.encode("utf-8") not in raw_bytes
    assert b"NEXUS__LLM__FAST__API_KEY" not in raw_bytes

    # Decrypts cleanly (survives fresh reads)
    assert creds.get_credential("NEXUS__LLM__FAST__API_KEY", path=store_path) == secret
    status = creds.credential_status("NEXUS__LLM__FAST__API_KEY", path=store_path)
    assert status["dpapi_has_key"] is True
    assert status["dpapi_readable"] is True
    assert secret not in str(status)

    # Overwrite refused without confirm_replace=True
    with pytest.raises(creds.CredentialExistsError):
        creds.set_credential("NEXUS__LLM__FAST__API_KEY", "new-secret", path=store_path)
    assert creds.get_credential("NEXUS__LLM__FAST__API_KEY", path=store_path) == secret

    # Overwrite succeeds with confirm_replace=True
    creds.set_credential(
        "NEXUS__LLM__FAST__API_KEY", "replaced-secret-value", confirm_replace=True, path=store_path
    )
    assert creds.get_credential("NEXUS__LLM__FAST__API_KEY", path=store_path) == "replaced-secret-value"

    # Delete refused without confirm_delete=True
    with pytest.raises(creds.CredentialStoreError):
        creds.delete_credential("NEXUS__LLM__FAST__API_KEY", path=store_path)
    assert creds.has_credential("NEXUS__LLM__FAST__API_KEY", path=store_path) is True

    # Delete succeeds with confirm_delete=True
    assert creds.delete_credential("NEXUS__LLM__FAST__API_KEY", confirm_delete=True, path=store_path) is True
    assert not store_path.exists()


@pytest.mark.unit
@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI test")
def test_dpapi_missing_credential_returns_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEXUS__LLM__FAST__API_KEY", raising=False)
    missing = tmp_path / "does_not_exist.dpapi"
    assert creds.resolve_api_key("NEXUS__LLM__FAST__API_KEY", path=missing) is None
    st = creds.credential_status("NEXUS__LLM__FAST__API_KEY", path=missing)
    assert st["configured"] is False
    assert st["source"] == "missing"


# ----------------------------------------------------------------------
# Phase 3 — FreeLLMAPI /v1/models Probe (rejects HTML /health!)
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_rejects_html_and_detects_auth_and_model_availability() -> None:
    def _mock_transport(handler):
        orig_async_client = httpx.AsyncClient

        def _factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return orig_async_client(*args, **kwargs)

        return patch.object(fllm.httpx, "AsyncClient", side_effect=_factory)

    # 1. HTML 200 (like FreeLLMAPI SPA /health) MUST NOT count as authenticated API readiness!
    with _mock_transport(
        lambda req: httpx.Response(
            200, headers={"content-type": "text/html"}, text="<!doctype html><html><body>SPA</body></html>"
        )
    ):
        r_html = await fllm.probe_freellmapi(api_key="dummy")
    assert r_html.authenticated is False
    assert r_html.status == fllm.STATUS_PROVIDER_UNAVAILABLE

    # 2. HTTP 401 -> auth_failure
    with _mock_transport(
        lambda req: httpx.Response(401, json={"error": {"message": "Invalid API key"}})
    ):
        r_auth = await fllm.probe_freellmapi(api_key="wrong")
    assert r_auth.authenticated is False
    assert r_auth.status == fllm.STATUS_AUTH_FAILURE

    # 3. Valid JSON with preferred model present -> model_available
    with _mock_transport(
        lambda req: httpx.Response(
            200,
            json={"object": "list", "data": [{"id": "qwen3.8-27b"}, {"id": "llama-3.3-70b"}]},
        )
    ):
        r_ok = await fllm.probe_freellmapi(
            preferred_model="openai/qwen3.8-27b", api_key="valid-test-key"
        )
    assert r_ok.authenticated is True
    assert r_ok.status == fllm.STATUS_MODEL_AVAILABLE
    assert r_ok.model_available is True
    assert r_ok.model_count == 2
    assert "valid-test-key" not in str(r_ok.to_dict())

    # 4. Valid JSON with preferred model missing -> model_unavailable
    with _mock_transport(
        lambda req: httpx.Response(200, json={"object": "list", "data": [{"id": "llama-3.3-70b"}]})
    ):
        r_miss = await fllm.probe_freellmapi(
            preferred_model="openai/nonexistent-model", api_key="valid-test-key"
        )
    assert r_miss.authenticated is True
    assert r_miss.status == fllm.STATUS_MODEL_UNAVAILABLE
    assert r_miss.model_available is False


# ----------------------------------------------------------------------
# Phase 3 — Lifecycle: Reuse Existing, No Duplicates, Owned-Only Shutdown
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manager_reuses_existing_unowned_instance_and_never_terminates_it(tmp_path: Path) -> None:
    launched: list[int] = []
    terminated: list[int] = []

    async def _fake_probe(**kwargs):
        return fllm.FreeLLMAPIProbeResult(
            status=fllm.STATUS_MODEL_AVAILABLE,
            base_url="http://127.0.0.1:31415/v1",
            authenticated=True,
            reachable=True,
            model_count=8,
        )

    mgr = fllm.FreeLLMAPIManager(
        ownership_path=tmp_path / "owner.json",
        port_open_fn=lambda h, p: True,
        find_pids_fn=lambda: [{"pid": 6252, "exe_path": r"C:\FreeLLMAPI.exe", "creation_date": "t0"}],
        launch_fn=lambda: launched.append(1) or 9999,
        terminate_fn=lambda pid: terminated.append(pid) or True,
        probe_fn=_fake_probe,
    )
    st = await mgr.ensure_running(preferred_model="openai/qwen3.8-27b")
    assert st.reused_existing is True
    assert st.owned_by_nexustrade is False
    assert st.pid == 6252
    assert launched == []

    # Shutdown MUST NOT terminate unowned PID 6252!
    stopped = await mgr.shutdown()
    assert stopped is False
    assert terminated == []


@pytest.mark.asyncio
async def test_manager_prevents_duplicate_launch_when_process_already_starting(tmp_path: Path) -> None:
    launched: list[int] = []
    calls = {"n": 0}

    def _port_open(h, p):
        calls["n"] += 1
        return calls["n"] >= 2

    async def _fake_probe(**kwargs):
        return fllm.FreeLLMAPIProbeResult(
            status=fllm.STATUS_CONNECTED,
            base_url="http://127.0.0.1:31415/v1",
            authenticated=True,
            reachable=True,
        )

    mgr = fllm.FreeLLMAPIManager(
        ownership_path=tmp_path / "owner.json",
        poll_interval_seconds=0.05,
        startup_timeout_seconds=2.0,
        port_open_fn=_port_open,
        find_pids_fn=lambda: [{"pid": 7777, "exe_path": r"C:\FreeLLMAPI.exe", "creation_date": "t1"}],
        launch_fn=lambda: launched.append(1) or 9999,
        probe_fn=_fake_probe,
    )
    st = await mgr.ensure_running()
    assert st.reused_existing is True
    assert st.owned_by_nexustrade is False
    assert launched == []


@pytest.mark.asyncio
async def test_manager_launches_records_ownership_and_stops_only_owned_instance(tmp_path: Path) -> None:
    fake_exe = tmp_path / "FreeLLMAPI.exe"
    fake_exe.write_bytes(b"stub")
    terminated: list[int] = []
    launched: list[int] = []
    running = {"up": False}

    def _launch():
        launched.append(4321)
        running["up"] = True
        return 4321

    def _get_ident(pid: int):
        if pid == 4321 and running["up"]:
            return {"pid": 4321, "exe_path": str(fake_exe), "creation_date": "2026-12-29T10:00:00"}
        return None

    async def _fake_probe(**kwargs):
        return fllm.FreeLLMAPIProbeResult(
            status=fllm.STATUS_MODEL_AVAILABLE,
            base_url="http://127.0.0.1:31415/v1",
            authenticated=True,
            reachable=True,
            model_available=True,
        )

    mgr = fllm.FreeLLMAPIManager(
        exe_path=fake_exe,
        ownership_path=tmp_path / "owner.json",
        poll_interval_seconds=0.05,
        startup_timeout_seconds=2.0,
        port_open_fn=lambda h, p: running["up"],
        find_pids_fn=lambda: [],
        get_identity_fn=_get_ident,
        launch_fn=_launch,
        terminate_fn=lambda pid: terminated.append(pid) or True,
        probe_fn=_fake_probe,
    )
    st = await mgr.ensure_running(preferred_model="openai/qwen3.8-27b")
    assert launched == [4321]
    assert st.owned_by_nexustrade is True
    assert st.pid == 4321
    assert (tmp_path / "owner.json").exists()

    # Refuses to stop if PID identity mismatches (simulated PID reuse)
    mgr_mismatch = fllm.FreeLLMAPIManager(
        exe_path=fake_exe,
        ownership_path=tmp_path / "owner.json",
        get_identity_fn=lambda pid: {"pid": 4321, "exe_path": r"C:\Other.exe", "creation_date": "other"},
        terminate_fn=lambda pid: terminated.append(pid) or True,
    )
    mgr_mismatch.state.owned_by_nexustrade = True
    mgr_mismatch.state.pid = 4321
    assert await mgr_mismatch.shutdown() is False
    assert terminated == []

    # Stops cleanly when identity matches
    assert await mgr.shutdown() is True
    assert terminated == [4321]
    assert not (tmp_path / "owner.json").exists()


@pytest.mark.asyncio
async def test_manager_never_blocks_when_exe_missing(tmp_path: Path) -> None:
    mgr = fllm.FreeLLMAPIManager(
        exe_path=tmp_path / "missing.exe",
        ownership_path=tmp_path / "owner.json",
        port_open_fn=lambda h, p: False,
        find_pids_fn=lambda: [],
    )
    st = await mgr.ensure_running()
    assert st.status == fllm.STATUS_PROVIDER_UNAVAILABLE
    assert st.owned_by_nexustrade is False
