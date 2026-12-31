param(
    [int]$Port = 8503,
    [string]$DbPath = ".nexustrade\news_trading\news_trading.sqlite3",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$StateDir = Join-Path $RepoRoot ".nexustrade\news_trading"
$PidFile = Join-Path $StateDir "dashboard.pid"
if (-not $PythonExe) {
    $LocalVenv = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $SiblingVenv = Join-Path (Split-Path $RepoRoot -Parent) "nexustrade\.venv\Scripts\python.exe"
    if (Test-Path $LocalVenv) {
        $PythonExe = $LocalVenv
    } elseif (Test-Path $SiblingVenv) {
        $PythonExe = $SiblingVenv
    } else {
        $PyCmd = Get-Command python -ErrorAction SilentlyContinue
        if (-not $PyCmd) {
            throw "No Python interpreter found. Pass -PythonExe explicitly."
        }
        $PythonExe = $PyCmd.Source
    }
}
if (-not (Test-Path $PythonExe)) {
    throw "Configured Python interpreter not found: $PythonExe"
}
$AppPath = Join-Path $RepoRoot "src\nexustrade\web\news_trading_app.py"

New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$env:PYTHONPATH = Join-Path $RepoRoot "src"
$env:NEXUSTRADE_NEWS_DB = $DbPath

$Proc = Start-Process `
    -FilePath $PythonExe `
    -ArgumentList @(
        "-m", "streamlit", "run", $AppPath,
        "--server.headless=true",
        "--server.address=127.0.0.1",
        "--server.port=$Port"
    ) `
    -WorkingDirectory $RepoRoot `
    -PassThru `
    -WindowStyle Hidden

Set-Content -Path $PidFile -Value $Proc.Id
Write-Host "Started NexusTrade News Trading Dashboard (PID $($Proc.Id)) at http://127.0.0.1:$Port"
Write-Host "DB: $DbPath (paper-only; manual approval mandatory)"
