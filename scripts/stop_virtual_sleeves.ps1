$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PidFile = Join-Path $RepoRoot ".nexustrade\virtual_sleeves\dashboard.pid"

if (-not (Test-Path $PidFile)) {
    Write-Host "No PID file found at $PidFile. Nothing to stop."
    exit 0
}

$TargetPid = [int](Get-Content $PidFile -ErrorAction SilentlyContinue)
if ($TargetPid -and (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) {
    Stop-Process -Id $TargetPid -Force
    Write-Host "Stopped isolated V2.3 virtual seven-sleeve dashboard (PID $TargetPid)."
} else {
    Write-Host "Recorded PID $TargetPid is not running."
}
Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
