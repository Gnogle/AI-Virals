param(
    [string]$PythonPath = "",
    [switch]$SkipDependencyInstall,
    [switch]$Updater
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if (-not $PythonPath) {
    $VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (Test-Path $VenvPython) {
        $PythonPath = $VenvPython
    } else {
        $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $PythonCommand) {
            throw "Python 3.10+ was not found. Install Python or pass -PythonPath with its executable path."
        }
        $PythonPath = $PythonCommand.Source
    }
}

if (-not (Test-Path $PythonPath) -and -not (Get-Command $PythonPath -ErrorAction SilentlyContinue)) {
    throw "Python executable was not found: $PythonPath"
}

& $PythonPath -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 'Clip Finder requires Python 3.10 or newer')"
if ($LASTEXITCODE -ne 0) {
    throw "The selected Python version is not supported."
}

if (-not $SkipDependencyInstall) {
    if (-not $Updater) {
        & $PythonPath -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) {
            throw "Dependency installation failed."
        }
    }
    & $PythonPath -m pip install "pyinstaller>=6.0"
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller installation failed."
    }
}

function Invoke-UpdaterBuild {
    $PreviousPyInstallerConfig = $env:PYINSTALLER_CONFIG_DIR
    try {
        $env:PYINSTALLER_CONFIG_DIR = Join-Path $ProjectRoot "build\pyinstaller-updater-config"
        & $PythonPath -m PyInstaller --clean --noconfirm clipfinder_updater.spec
        if ($LASTEXITCODE -ne 0) {
            throw "Clip Finder updater build failed."
        }
    } finally {
        $env:PYINSTALLER_CONFIG_DIR = $PreviousPyInstallerConfig
    }
}

if ($Updater) {
    Invoke-UpdaterBuild
    $UpdaterExecutable = Join-Path $ProjectRoot "dist\ClipFinderUpdater.exe"
    if (-not (Test-Path $UpdaterExecutable)) {
        throw "Updater build completed without producing $UpdaterExecutable."
    }
    Write-Host "Built Clip Finder updater"
    Write-Host "Updater: $UpdaterExecutable"
    return
}

$Version = (& $PythonPath -c "from clipfinder import __version__; print(__version__)" | Select-Object -Last 1).Trim()
if ($LASTEXITCODE -ne 0 -or $Version -notmatch '^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$') {
    throw "Could not read a valid application version from clipfinder.__version__."
}

& $PythonPath -m PyInstaller --clean --noconfirm clipfinder.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

Invoke-UpdaterBuild

$BundleDirectory = Join-Path $ProjectRoot "dist\ClipFinder"
if (-not (Test-Path (Join-Path $BundleDirectory "ClipFinder.exe"))) {
    throw "Build completed without producing dist\ClipFinder\ClipFinder.exe."
}
if (-not (Test-Path (Join-Path $ProjectRoot "dist\ClipFinderUpdater.exe"))) {
    throw "Build completed without producing dist\ClipFinderUpdater.exe."
}

$ArchivePath = Join-Path $ProjectRoot "dist\ClipFinder-v$Version-windows-x64.zip"
if (Test-Path $ArchivePath) {
    Remove-Item $ArchivePath -Force
}
Compress-Archive -Path (Join-Path $BundleDirectory "*") -DestinationPath $ArchivePath -CompressionLevel Optimal

Write-Host "Built Clip Finder $Version"
Write-Host "Application: $BundleDirectory\ClipFinder.exe"
Write-Host "Release ZIP: $ArchivePath"
Write-Host "Updater: $(Join-Path $ProjectRoot 'dist\ClipFinderUpdater.exe')"