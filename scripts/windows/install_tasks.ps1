# Creates two Windows scheduled tasks for the CURRENT user (run once in PowerShell):
#   TradingAgent       starts at logon, restarts itself if it stops
#   TradingAgentLearn  every Saturday 10:00 (forex is closed on Saturdays)
# NOTE: written for Windows 10/11 but not tested by the author; check Task Scheduler afterwards.
# Remove with:  Unregister-ScheduledTask -TaskName TradingAgent -Confirm:$false  (same for ...Learn)
$ErrorActionPreference = "Stop"
$scripts = $PSScriptRoot
$pwsh = (Get-Command powershell.exe).Source

$agentAction = New-ScheduledTaskAction -Execute $pwsh `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$scripts\run_agent.ps1`""
$agentSettings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName "TradingAgent" -Action $agentAction -Trigger (New-ScheduledTaskTrigger -AtLogOn) `
    -Settings $agentSettings -Description "Forex signal agent (signal-only)" -Force | Out-Null

$learnAction = New-ScheduledTaskAction -Execute $pwsh `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$scripts\learn_agent.ps1`""
$learnSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 6)
Register-ScheduledTask -TaskName "TradingAgentLearn" -Action $learnAction `
    -Trigger (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday -At 10:00) `
    -Settings $learnSettings -Description "Weekly learning job" -Force | Out-Null

# keep the laptop awake while plugged in (the agent needs the PC running during market hours)
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
Write-Host "Tasks created. Start the agent now with: Start-ScheduledTask -TaskName TradingAgent"
