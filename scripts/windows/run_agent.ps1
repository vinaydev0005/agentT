# Starts the agent loop. Loads .env (Telegram/OANDA keys) and the virtual environment.
# Used by the scheduled task created with install_tasks.ps1; you can also run it by hand.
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
tradingagent run *>> "$root\logs\agent.log"
