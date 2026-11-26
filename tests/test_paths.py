from pathlib import Path
import sys

from clipfinder.paths import application_bin_dir, application_resource_path, remove_stale_updater


def test_source_checkout_resource_resolves_from_project_root() -> None:
    assert application_resource_path("favicon.ico") == Path(__file__).resolve().parents[1] / "favicon.ico"


def test_frozen_resource_resolves_from_internal_bundle(tmp_path: Path, monkeypatch) -> None:
    internal_root = tmp_path / "_internal"
    internal_root.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal_root), raising=False)

    assert application_resource_path("favicon.ico") == internal_root / "favicon.ico"


def test_frozen_bundle_uses_adjacent_bin_if_present(tmp_path: Path, monkeypatch) -> None:
    executable = tmp_path / "dist" / "ClipFinder.exe"
    adjacent_bin = executable.parent / "bin"
    adjacent_bin.mkdir(parents=True)
    internal_bin = tmp_path / "_internal" / "bin"
    internal_bin.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "_internal"), raising=False)

    assert application_bin_dir() == adjacent_bin


def test_frozen_bundle_falls_back_to_internal_bin(tmp_path: Path, monkeypatch) -> None:
    executable = tmp_path / "dist" / "ClipFinder.exe"
    executable.parent.mkdir(parents=True)
    internal_bin = tmp_path / "_internal" / "bin"
    internal_bin.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "_internal"), raising=False)

    assert application_bin_dir() == internal_bin


def test_remove_stale_updater_deletes_adjacent_updater(tmp_path: Path, monkeypatch) -> None:
    executable = tmp_path / "ClipFinder.exe"
    executable.touch()
    updater = tmp_path / "ClipFinderUpdater.exe"
    updater.touch()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))

    assert remove_stale_updater() is True
    assert not updater.exists()


def test_remove_stale_updater_does_nothing_outside_frozen_app(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "ClipFinder.exe"))
    updater = tmp_path / "ClipFinderUpdater.exe"
    updater.touch()

    assert remove_stale_updater() is False
    assert updater.exists()