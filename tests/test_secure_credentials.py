from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from keyring.errors import PasswordDeleteError

from clipfinder import secure_credentials


def test_save_credentials_uses_dpapi_after_windows_keyring_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = {"openai": "existing-key"}
    writes: list[dict[str, str]] = []
    fallback_path = tmp_path / "fallback.dpapi"
    fallback_path.touch()

    def fail_write(_service: str, _name: str, _secret: str) -> None:
        raise OSError(8, "CredWrite failed")

    monkeypatch.setattr(secure_credentials.sys, "platform", "win32")
    monkeypatch.setattr(secure_credentials, "_credential_path", lambda: fallback_path)
    monkeypatch.setattr(secure_credentials, "load_dpapi_credentials", lambda: stored.copy())
    monkeypatch.setattr(secure_credentials, "save_dpapi_credentials", lambda values: writes.append(values.copy()))

    result = secure_credentials.save_credentials(
        {"google": "new-google-key"}, SimpleNamespace(set_password=fail_write)
    )

    assert result == "windows-encrypted-fallback"
    assert writes == [{"openai": "existing-key", "google": "new-google-key"}]


def test_load_credentials_uses_dpapi_override_and_fills_missing_keyring_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(secure_credentials.sys, "platform", "win32")
    monkeypatch.setattr(
        secure_credentials, "load_dpapi_credentials", lambda: {"google": "fallback", "anthropic": "encrypted"}
    )
    keyring = SimpleNamespace(
        get_password=lambda _service, name: "keyring" if name == "google" else None,
    )

    result = secure_credentials.load_credentials(("google", "anthropic"), keyring)

    assert result == {"google": "fallback", "anthropic": "encrypted"}


def test_save_credentials_removes_explicitly_deleted_keyring_entry() -> None:
    stored = {"google_extra_old": "old-key"}
    keyring = SimpleNamespace(
        set_password=lambda _service, name, secret: stored.__setitem__(name, secret),
        delete_password=lambda _service, name: stored.pop(name),
    )

    secure_credentials.save_credentials({}, keyring, replace_names=("google_extra_old",))

    assert stored == {}


def test_save_credentials_ignores_already_missing_keyring_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(secure_credentials.sys, "platform", "win32")
    monkeypatch.setattr(secure_credentials, "_credential_path", lambda: tmp_path / "credentials.dpapi")

    def delete_missing_password(service: str, _name: str) -> None:
        raise PasswordDeleteError(service)

    keyring = SimpleNamespace(delete_password=delete_missing_password)

    result = secure_credentials.save_credentials(
        {}, keyring, replace_names=("google_extra_7",)
    )

    assert result == "keyring"


def test_dpapi_credential_file_does_not_store_plaintext(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(secure_credentials, "_dpapi_protect", lambda data: b"encrypted:" + data.hex().encode())
    monkeypatch.setattr(
        secure_credentials,
        "_dpapi_unprotect",
        lambda data: bytes.fromhex(data.removeprefix(b"encrypted:").decode()),
    )
    secret = "private-google-key"

    secure_credentials.save_dpapi_credentials({"google": secret})
    path = tmp_path / "ClipFinder" / "credentials.dpapi"

    assert secret.encode() not in path.read_bytes()
    assert secure_credentials.load_dpapi_credentials() == {"google": secret}