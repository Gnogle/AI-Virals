"""Secure GUI credential storage with a Windows DPAPI fallback."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any


SERVICE_NAME = "clipfinder"


def _is_missing_keyring_password(error: Exception) -> bool:
    try:
        from keyring.errors import PasswordDeleteError
    except ImportError:
        return False
    return isinstance(error, PasswordDeleteError)


def save_credentials(
    credentials: dict[str, str],
    keyring_module: Any | None = None,
    replace_names: tuple[str, ...] = (),
) -> str:
    """Store secrets in the OS keyring, falling back to per-user Windows DPAPI."""
    if not credentials and not replace_names:
        return "keyring"
    failures: dict[str, str] = {}
    deletion_error: Exception | None = None
    try:
        if keyring_module is None:
            import keyring as keyring_module
    except Exception as error:
        failures.update(credentials)
        keyring_error: Exception | None = error
    else:
        keyring_error = None
        for name, secret in credentials.items():
            try:
                keyring_module.set_password(SERVICE_NAME, name, secret)
            except Exception as error:
                failures[name] = secret
                keyring_error = error
        for name in replace_names:
            if name in credentials:
                continue
            try:
                keyring_module.delete_password(SERVICE_NAME, name)
            except Exception as error:
                if _is_missing_keyring_password(error):
                    continue
                deletion_error = deletion_error or error
                keyring_error = error

    if sys.platform != "win32":
        if keyring_error is not None:
            raise RuntimeError(f"OS keyring could not save credentials: {keyring_error}") from keyring_error
        return "keyring"

    fallback_path = _credential_path()
    try:
        stored = load_dpapi_credentials() if fallback_path.is_file() else {}
        for name in credentials:
            if name in failures:
                stored[name] = failures[name]
            else:
                stored.pop(name, None)
        for name in replace_names:
            if name not in credentials:
                stored.pop(name, None)
        if stored:
            save_dpapi_credentials(stored)
        elif fallback_path.is_file():
            fallback_path.unlink()
    except Exception as fallback_error:
        if keyring_error is None:
            raise RuntimeError(f"Could not update the encrypted Windows credential backup: {fallback_error}") from fallback_error
        raise RuntimeError(
            f"Windows Credential Manager could not save credentials ({keyring_error}); "
            f"encrypted Windows fallback also failed ({fallback_error})"
        ) from fallback_error
    if deletion_error is not None:
        raise RuntimeError(f"Could not remove a saved API key from the OS keyring: {deletion_error}") from deletion_error
    return "windows-encrypted-fallback" if failures else "keyring"


def load_credentials(names: tuple[str, ...], keyring_module: Any | None = None) -> dict[str, str]:
    """Load credentials from keyring, filling gaps from the encrypted Windows fallback."""
    credentials: dict[str, str] = {}
    try:
        if keyring_module is None:
            import keyring as keyring_module
        for name in names:
            try:
                secret = keyring_module.get_password(SERVICE_NAME, name)
            except Exception:
                secret = None
            if secret:
                credentials[name] = secret
    except ImportError:
        pass
    if sys.platform == "win32":
        try:
            fallback = load_dpapi_credentials()
        except (OSError, ValueError, RuntimeError):
            fallback = {}
        for name in names:
            if fallback.get(name):
                credentials[name] = fallback[name]
    return credentials


def _credential_path() -> Path:
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return local_app_data / "ClipFinder" / "credentials.dpapi"


def save_dpapi_credentials(credentials: dict[str, str]) -> None:
    """Encrypt credentials for the current Windows user and atomically write them."""
    encrypted = _dpapi_protect(json.dumps(credentials, ensure_ascii=False).encode("utf-8"))
    destination = _credential_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(encrypted)
    temporary.replace(destination)


def load_dpapi_credentials() -> dict[str, str]:
    """Read and decrypt the per-user Windows credential fallback."""
    path = _credential_path()
    if not path.is_file():
        return {}
    payload = json.loads(_dpapi_unprotect(path.read_bytes()).decode("utf-8"))
    if not isinstance(payload, dict) or any(not isinstance(value, str) for value in payload.values()):
        raise ValueError("Encrypted credential file has an invalid structure")
    return payload


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]


def _dpapi_transform(data: bytes, protect: bool) -> bytes:
    if sys.platform != "win32":
        raise RuntimeError("Windows DPAPI is only available on Windows")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    function = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    if protect:
        function.argtypes = [
            ctypes.POINTER(_DataBlob), wintypes.LPCWSTR, ctypes.POINTER(_DataBlob),
            wintypes.LPVOID, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(_DataBlob),
        ]
    else:
        function.argtypes = [
            ctypes.POINTER(_DataBlob), ctypes.POINTER(wintypes.LPWSTR), ctypes.POINTER(_DataBlob),
            wintypes.LPVOID, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(_DataBlob),
        ]
    function.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL

    source_buffer = ctypes.create_string_buffer(data)
    source = _DataBlob(len(data), ctypes.cast(source_buffer, ctypes.POINTER(ctypes.c_byte)))
    destination = _DataBlob()
    description = wintypes.LPWSTR()
    description_pointer = ctypes.byref(description) if not protect else None
    arguments = [ctypes.byref(source)]
    arguments.append(description_pointer)
    arguments.extend([None, None, None, 0x1, ctypes.byref(destination)])
    if not function(*arguments):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(destination.pbData, destination.cbData)
    finally:
        kernel32.LocalFree(destination.pbData)
        if description:
            kernel32.LocalFree(description)


def _dpapi_protect(data: bytes) -> bytes:
    return _dpapi_transform(data, protect=True)


def _dpapi_unprotect(data: bytes) -> bytes:
    return _dpapi_transform(data, protect=False)