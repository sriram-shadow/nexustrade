<#
.SYNOPSIS
  Securely store, check, verify, or delete the FreeLLMAPI unified API key
  using Windows DPAPI (CurrentUser scope). Never prints or logs the key.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup_freellmapi_key.ps1
  powershell -ExecutionPolicy Bypass -File scripts\setup_freellmapi_key.ps1 -Action verify
  powershell -ExecutionPolicy Bypass -File scripts\setup_freellmapi_key.ps1 -Action status
#>
param(
    [ValidateSet("set", "status", "verify", "delete")]
    [string]$Action = "set",
    [string]$BaseUrl = "http://127.0.0.1:31415/v1",
    [string]$Model = "openai/qwen3.8-27b",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $RepoRoot "src"
$CredName = "NEXUS__LLM__FAST__API_KEY"

if (-not [string]::IsNullOrWhiteSpace($PythonExe)) {
    if (Test-Path -LiteralPath $PythonExe -PathType Leaf) {
        $PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path
    } else {
        $overrideCmd = Get-Command -Name $PythonExe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -eq $overrideCmd) {
            throw "Specified Python interpreter was not found: '$PythonExe'."
        }
        $PythonExe = $overrideCmd.Source
    }
} else {
    $LocalVenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $LocalVenvPython -PathType Leaf) {
        $PythonExe = $LocalVenvPython
    } else {
        $PathPython = Get-Command -Name "python" -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -eq $PathPython) {
            throw "No Python interpreter found. Checked '$LocalVenvPython' and 'python' on PATH. Specify -PythonExe <path>."
        }
        $PythonExe = $PathPython.Source
    }
}

switch ($Action) {
    "status" {
        & $PythonExe -B -m nexustrade.llm.credentials status --name $CredName
        exit $LASTEXITCODE
    }
    "verify" {
        & $PythonExe -B -m nexustrade.llm.credentials verify --base-url $BaseUrl --model $Model
        exit $LASTEXITCODE
    }
    "delete" {
        $confirm = Read-Host "Type DELETE to remove stored credential '$CredName'"
        if ($confirm -cne "DELETE") {
            Write-Host "Cancelled. Existing credential left untouched."
            exit 0
        }
        & $PythonExe -B -m nexustrade.llm.credentials delete --name $CredName --yes
        exit $LASTEXITCODE
    }
    "set" {
        $statusJson = & $PythonExe -B -m nexustrade.llm.credentials status --name $CredName | ConvertFrom-Json
        $replaceArgs = @()
        if ($statusJson.dpapi_has_key) {
            Write-Host "An encrypted credential for '$CredName' already exists at: $($statusJson.dpapi_file)"
            $confirm = Read-Host "Type YES to overwrite the existing credential"
            if ($confirm -cne "YES") {
                Write-Host "Cancelled. Existing credential left untouched."
                exit 0
            }
            $replaceArgs = @("--replace")
        }

        $secureKey = Read-Host "Enter FreeLLMAPI unified API key (input masked)" -AsSecureString
        $bstr = [IntPtr]::Zero
        $plain = $null
        try {
            $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
            $plain = [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
            if ([string]::IsNullOrWhiteSpace($plain)) {
                Write-Error "Empty key entered; nothing saved."
                exit 1
            }
            # Pipe secret via stdin only (never via command-line arguments).
            $plain | & $PythonExe -B -m nexustrade.llm.credentials set --name $CredName --stdin @replaceArgs
            $code = $LASTEXITCODE
        } finally {
            if ($bstr -ne [IntPtr]::Zero) {
                [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
            }
            $plain = $null
            $secureKey.Dispose()
        }
        if ($code -ne 0) {
            exit $code
        }
        Write-Host ""
        Write-Host "Verifying authentication against $BaseUrl/models ..."
        & $PythonExe -B -m nexustrade.llm.credentials verify --base-url $BaseUrl --model $Model
        exit $LASTEXITCODE
    }
}
