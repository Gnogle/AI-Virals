from pathlib import Path

root = Path(SPECPATH)
icon_path = root / "favicon.ico"

analysis = Analysis(
    [str(root / "clipfinder_updater.py")],
    pathex=[str(root)],
    binaries=[],
    datas=[],
    hiddenimports=[],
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
    analysis.binaries,
    analysis.datas,
    [],
    name="ClipFinderUpdater",
    icon=str(icon_path),
    console=False,
    upx=True,
    disable_windowed_traceback=False,
)