# Weekly learning job: analytics, health checks, parameter tuning, ML filter training.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
. "$root\.venv\Scripts\Activate.ps1"
if (Test-Path "$root\.env") {
    Get-Content "$root\.env" | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') { Set-Item "env:$($matches[1])" $matches[2] }
    }
}
New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null
tradingagent learn *>> "$root\logs\learn.log"
