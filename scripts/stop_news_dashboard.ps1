$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PidFile = Join-Path $RepoRoot ".nexustrade\news_trading\dashboard.pid"

if (-not (Test-Path $PidFile)) {
    Write-Host "No PID file found at $PidFile."
    exit 0
}
$TargetPid = [int](Get-Content $PidFile -ErrorAction SilentlyContinue)
if ($TargetPid -and (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) {
    Stop-Process -Id $TargetPid -Force
    Write-Host "Stopped News Trading Dashboard (PID $TargetPid)."
}
Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
