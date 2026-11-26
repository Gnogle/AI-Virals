# PyInstaller entry point for the Clip Finder desktop application.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

root = Path(SPECPATH)
qt_datas = collect_data_files("PySide6", includes=["plugins/platforms/*", "plugins/multimedia/*"])
qt_binaries = collect_dynamic_libs("PySide6")
ctranslate2_binaries = collect_dynamic_libs("ctranslate2")
faster_whisper_datas = collect_data_files("faster_whisper", includes=["assets/*.onnx"])
bin_datas = [(str(root / "bin"), "bin")] if (root / "bin").is_dir() else []
icon_path = root / "favicon.ico"
if not icon_path.is_file():
    raise FileNotFoundError(f"Application icon not found: {icon_path}")

analysis = Analysis(
    [str(root / "clipfinder" / "gui" / "app.py")],
    pathex=[str(root)],
    binaries=qt_binaries + ctranslate2_binaries,
    datas=qt_datas + faster_whisper_datas + bin_datas + [(str(icon_path), ".")],
    hiddenimports=[
        "clipfinder.gui.main_window",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "keyring.backends.Windows",
    ] + collect_submodules("keyring.backends"),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(analysis.pure)
executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="ClipFinder",
    icon=str(icon_path),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

collection = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=True,
    upx_exclude=["ctranslate2.dll", "libiomp5md.dll", "cudnn64_9.dll"],
    name="ClipFinder",
)