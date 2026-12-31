param(
    [int]$Port = 8502,
    [string]$DbPath = ".nexustrade\virtual_sleeves\v2_3_paper_ledger.sqlite3"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$StateDir = Join-Path $RepoRoot ".nexustrade\virtual_sleeves"
$PidFile = Join-Path $StateDir "dashboard.pid"
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$AppPath = Join-Path $RepoRoot "src\nexustrade\web\virtual_sleeves_app.py"

if (-not (Test-Path $PythonExe)) {
    throw "Project virtualenv Python not found at $PythonExe"
}

New-Item -ItemType Directory -Force -Path $StateDir | Out-Null

if (Test-Path $PidFile) {
    $ExistingPid = [int](Get-Content $PidFile -ErrorAction SilentlyContinue)
    if ($ExistingPid -and (Get-Process -Id $ExistingPid -ErrorAction SilentlyContinue)) {
        Write-Host "Virtual seven-sleeve dashboard already running (PID $ExistingPid) on port $Port."
        exit 0
    }
}

$env:PYTHONPATH = Join-Path $RepoRoot "src"
$env:NEXUSTRADE_VIRTUAL_SLEEVES_DB = $DbPath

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
Write-Host "Started isolated V2.3 virtual seven-sleeve dashboard (PID $($Proc.Id)) at http://127.0.0.1:$Port"
Write-Host "Ledger DB: $DbPath (paper-only; no automatic trading)"
