"""Secure Windows DPAPI (CurrentUser) credential storage for NexusTrade.

Design guarantees:
- Encrypts credentials with Windows ``CryptProtectData`` / ``CryptUnprotectData``
  under CurrentUser scope (survives application and Windows restarts for the
  same Windows user account).
- Stores the opaque encrypted blob strictly outside the repository at
  ``%LOCALAPPDATA%\\NexusTrade\\credentials.dpapi``.
- Restricts NTFS permissions on the credential file to the current Windows user.
- Zero plaintext secrets in source code, YAML, ``.env``, CLI arguments, or logs.
- Refuses to overwrite or delete an existing credential without explicit
  confirmation.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

FREELLMAPI_KEY_NAME = "NEXUS__LLM__FAST__API_KEY"
_CRYPTPROTECT_UI_FORBIDDEN = 0x1
_ENTROPY_BYTES = b"NexusTrade.DPAPI.v1"


class CredentialStoreError(RuntimeError):
    """Raised on secure credential storage errors (never includes secret values)."""


class CredentialExistsError(CredentialStoreError):
    """Raised when attempting to overwrite an existing credential without confirmation."""


class CredentialNotFoundError(CredentialStoreError):
    """Raised when a requested credential does not exist."""


def default_credential_path() -> Path:
    """Return the per-user DPAPI credential file path strictly outside the repo."""
    override = os.environ.get("NEXUSTRADE_CREDENTIAL_FILE", "").strip()
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "NexusTrade" / "credentials.dpapi"
    return Path.home() / ".config" / "nexustrade" / "credentials.dpapi"


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _make_blob(data: bytes) -> tuple[_DataBlob, Any]:
    buf = ctypes.create_string_buffer(data, len(data))
    blob = _DataBlob(
        len(data),
        ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)),
    )
    return blob, buf


def _dpapi_protect(plaintext: bytes) -> bytes:
    """Encrypt bytes using Windows DPAPI CurrentUser scope."""
    if sys.platform != "win32":
        raise CredentialStoreError("Windows DPAPI is only available on Windows.")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob, _in_buf = _make_blob(plaintext)
    ent_blob, _ent_buf = _make_blob(_ENTROPY_BYTES)
    out_blob = _DataBlob()

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "NexusTrade Credential Store",
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise CredentialStoreError(
            f"DPAPI CryptProtectData failed (WinError {ctypes.GetLastError()})"
        )
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(ciphertext: bytes) -> bytes:
    """Decrypt bytes using Windows DPAPI CurrentUser scope."""
    if sys.platform != "win32":
        raise CredentialStoreError("Windows DPAPI is only available on Windows.")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob, _in_buf = _make_blob(ciphertext)
    ent_blob, _ent_buf = _make_blob(_ENTROPY_BYTES)
    out_blob = _DataBlob()
    desc = wintypes.LPWSTR()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        ctypes.byref(desc),
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise CredentialStoreError(
            f"DPAPI CryptUnprotectData failed (WinError {ctypes.GetLastError()})"
        )
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if desc:
            kernel32.LocalFree(desc)
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def _restrict_file_acl_to_current_user(path: Path, *, is_dir: bool = False) -> None:
    """Restrict NTFS permissions strictly to the current Windows user."""
    if sys.platform != "win32":
        try:
            os.chmod(path, 0o700 if is_dir else 0o600)
        except OSError:
            pass
        return
    domain = os.environ.get("USERDOMAIN", "").strip()
    username = os.environ.get("USERNAME", "").strip()
    if not username:
        return
    principal = f"{domain}\\{username}" if domain else username
    # Full control for current user only (needed on Windows for atomic replace/delete);
    # dirs get (OI)(CI) inheritance flags so files inside remain accessible to the owner.
    perm = f"{principal}:(OI)(CI)F" if is_dir else f"{principal}:F"
    try:
        subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", perm],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as exc:
        raise CredentialStoreError(
            f"Failed to restrict permissions on credential file: {type(exc).__name__}"
        ) from exc


def _load_blob_dict(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    raw = path.read_bytes()
    if not raw:
        return {}
    decrypted = _dpapi_unprotect(raw)
    try:
        payload = json.loads(decrypted.decode("utf-8"))
    except Exception as exc:
        raise CredentialStoreError("Credential store payload could not be decoded.") from exc
    if not isinstance(payload, dict):
        raise CredentialStoreError("Credential store payload has unexpected structure.")
    return {str(k): str(v) for k, v in payload.items() if isinstance(k, str) and isinstance(v, str)}


def _save_blob_dict(path: Path, data: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Only restrict parent dir ACL for our dedicated NexusTrade directory (never arbitrary temp
    # dirs).
    if sys.platform == "win32" and path.parent.name.lower() == "nexustrade":
        try:
            _restrict_file_acl_to_current_user(path.parent, is_dir=True)
        except CredentialStoreError:
            pass
    plaintext = json.dumps(data, separators=(",", ":")).encode("utf-8")
    ciphertext = _dpapi_protect(plaintext)

    fd, tmp_name = tempfile.mkstemp(prefix=".cred_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(ciphertext)
            handle.flush()
            os.fsync(handle.fileno())
        _restrict_file_acl_to_current_user(tmp_path)
        os.replace(tmp_path, path)
        _restrict_file_acl_to_current_user(path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def has_credential(name: str, *, path: Path | None = None) -> bool:
    """Return True if a non-empty credential with ``name`` exists in DPAPI storage."""
    target = path or default_credential_path()
    if not target.exists():
        return False
    try:
        data = _load_blob_dict(target)
    except CredentialStoreError:
        return False
    return bool(data.get(name, "").strip())


def get_credential(name: str, *, path: Path | None = None) -> str | None:
    """Retrieve a decrypted credential value from DPAPI storage or None if absent."""
    target = path or default_credential_path()
    if not target.exists():
        return None
    data = _load_blob_dict(target)
    value = data.get(name, "").strip()
    return value or None


def set_credential(
    name: str,
    value: str,
    *,
    confirm_replace: bool = False,
    path: Path | None = None,
) -> Path:
    """Encrypt and persist a credential under Windows DPAPI CurrentUser scope.

    Refuses to overwrite an existing credential unless ``confirm_replace=True``.
    """
    clean_name = name.strip()
    clean_value = value.strip()
    if not clean_name:
        raise CredentialStoreError("Credential name must not be empty.")
    if not clean_value:
        raise CredentialStoreError("Credential value must not be empty.")

    target = path or default_credential_path()
    data = _load_blob_dict(target) if target.exists() else {}
    if data.get(clean_name, "").strip() and not confirm_replace:
        raise CredentialExistsError(
            f"Credential '{clean_name}' already exists. Pass confirm_replace=True to overwrite."
        )
    data[clean_name] = clean_value
    _save_blob_dict(target, data)
    return target


def delete_credential(
    name: str,
    *,
    confirm_delete: bool = False,
    path: Path | None = None,
) -> bool:
    """Delete a stored credential only when ``confirm_delete=True``."""
    if not confirm_delete:
        raise CredentialStoreError(
            f"Explicit confirmation required to delete credential '{name}'."
        )
    target = path or default_credential_path()
    if not target.exists():
        raise CredentialNotFoundError(f"Credential store does not exist: {target}")
    data = _load_blob_dict(target)
    if name not in data:
        return False
    data.pop(name, None)
    if data:
        _save_blob_dict(target, data)
    else:
        target.unlink(missing_ok=True)
    return True


def resolve_api_key(
    name: str = FREELLMAPI_KEY_NAME,
    *,
    env_override: str | None = None,
    path: Path | None = None,
) -> str | None:
    """Resolve an API key from explicit value, env var, or DPAPI store.

    Never writes the key into ``os.environ`` or logs.
    """
    if env_override and env_override.strip():
        return env_override.strip()
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val
    try:
        return get_credential(name, path=path)
    except CredentialStoreError:
        return None


def credential_status(
    name: str = FREELLMAPI_KEY_NAME,
    *,
    path: Path | None = None,
) -> dict[str, Any]:
    """Return non-secret metadata describing whether ``name`` is configured."""
    target = path or default_credential_path()
    env_set = bool(os.environ.get(name, "").strip())
    dpapi_exists = target.exists()
    dpapi_readable = False
    dpapi_has_key = False
    error: str | None = None
    if dpapi_exists:
        try:
            data = _load_blob_dict(target)
            dpapi_readable = True
            dpapi_has_key = bool(data.get(name, "").strip())
        except CredentialStoreError as exc:
            error = str(exc)
    return {
        "name": name,
        "env_set": env_set,
        "dpapi_file": str(target),
        "dpapi_file_exists": dpapi_exists,
        "dpapi_readable": dpapi_readable,
        "dpapi_has_key": dpapi_has_key,
        "configured": env_set or dpapi_has_key,
        "source": "env" if env_set else ("dpapi" if dpapi_has_key else "missing"),
        "error": error,
    }


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse
    import getpass

    parser = argparse.ArgumentParser(
        prog="python -m nexustrade.llm.credentials",
        description=(
            "Manage NexusTrade Windows DPAPI-protected LLM credentials (never echoes secrets)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_set = sub.add_parser("set", help="Store a credential encrypted with Windows DPAPI.")
    p_set.add_argument("--name", default=FREELLMAPI_KEY_NAME)
    p_set.add_argument(
        "--stdin", action="store_true", help="Read secret from stdin instead of interactive prompt."
    )
    p_set.add_argument("--replace", action="store_true", help=(
        "Confirm replacing an existing credential."
    ))

    p_status = sub.add_parser("status", help="Show non-secret storage status.")
    p_status.add_argument("--name", default=FREELLMAPI_KEY_NAME)

    p_del = sub.add_parser("delete", help="Delete a stored credential (requires --yes).")
    p_del.add_argument("--name", default=FREELLMAPI_KEY_NAME)
    p_del.add_argument("--yes", action="store_true", help="Confirm deletion.")

    p_verify = sub.add_parser("verify", help=(
        "Verify FreeLLMAPI /v1/models auth without revealing the key."
    ))
    p_verify.add_argument("--base-url", default="http://127.0.0.1:31415/v1")
    p_verify.add_argument("--model", default="openai/qwen3.8-27b")

    args = parser.parse_args(argv)

    if args.command == "status":
        print(json.dumps(credential_status(args.name), indent=2))
        return 0

    if args.command == "set":
        exists = has_credential(args.name)
        if exists and not args.replace:
            print(
                f"Credential '{args.name}' already exists. Re-run with --replace after confirming "
                "overwrite.",
                file=sys.stderr,
            )
            return 2
        if args.stdin:
            secret = sys.stdin.read().strip()
        else:
            secret = getpass.getpass(f"Enter value for {args.name} (input hidden): ").strip()
        if not secret:
            print("No value entered; nothing saved.", file=sys.stderr)
            return 1
        out_path = set_credential(args.name, secret, confirm_replace=bool(args.replace))
        # Drop local reference promptly.
        secret = ""
        print(f"Saved '{args.name}' encrypted with Windows DPAPI (CurrentUser) to: {out_path}")
        return 0

    if args.command == "delete":
        if not args.yes:
            print("Refusing to delete without --yes confirmation.", file=sys.stderr)
            return 2
        deleted = delete_credential(args.name, confirm_delete=True)
        print(f"Deleted '{args.name}': {deleted}")
        return 0

    if args.command == "verify":
        import asyncio

        from nexustrade.llm.freellmapi import probe_freellmapi

        result = asyncio.run(
            probe_freellmapi(base_url=args.base_url, preferred_model=args.model)
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.authenticated else 1

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli_main())
