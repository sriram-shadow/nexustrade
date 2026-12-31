param(
    [int]$Port = 8504,
    [string]$IntegratedDb = ".nexustrade\integrated_paper\integrated_paper_ledger.sqlite3",
    [string]$V23Db = ".nexustrade\integrated_paper\v2_3_sleeves.sqlite3",
    [string]$NewsDb = ".nexustrade\integrated_paper\news_trading.sqlite3",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$AppPath = Join-Path $RepoRoot "src\nexustrade\web\integrated_paper_app.py"

if (-not $PythonExe) {
    $LocalVenv = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $SiblingVenv = Join-Path (Split-Path $RepoRoot -Parent) "nexustrade\.venv\Scripts\python.exe"
    if (Test-Path $LocalVenv) {
        $PythonExe = $LocalVenv
    } elseif (Test-Path $SiblingVenv) {
        $PythonExe = $SiblingVenv
    } else {
        $Cmd = Get-Command python -ErrorAction SilentlyContinue
        if ($Cmd) {
            $PythonExe = $Cmd.Source
        } else {
            throw "No Python interpreter found. Pass -PythonExe explicitly."
        }
    }
}

$env:PYTHONPATH = Join-Path $RepoRoot "src"
$env:NEXUSTRADE_INTEGRATED_DB = $IntegratedDb
$env:NEXUSTRADE_INTEGRATED_V23_DB = $V23Db
$env:NEXUSTRADE_INTEGRATED_NEWS_DB = $NewsDb

Write-Host "Starting NexusTrade 2.0 integrated paper dashboard at http://127.0.0.1:$Port"
Write-Host "Paper-only; manual approval required; live execution disabled."
& $PythonExe -m streamlit run $AppPath --server.headless=true --server.address=127.0.0.1 --server.port=$Port
