# Register (or update) a Windows scheduled task that runs refresh.ps1 every
# Monday at 9:00 AM. If the computer is off at that time, it runs at the
# next start-up.
#
#   powershell -ExecutionPolicy Bypass -File scripts\register_task.ps1
#
# Remove it with:
#   Unregister-ScheduledTask -TaskName "ROY Predictor Weekly Refresh" -Confirm:$false

$TaskName = "ROY Predictor Weekly Refresh"
$Script = Join-Path $PSScriptRoot "refresh.ps1"

$Action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$Script`""
$Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday -At 9am
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
    -Description "Downloads the latest NBA rookie stats and updates the ROY ladder." -Force | Out-Null
Write-Output "Registered '$TaskName' (weekly, Mondays 9:00 AM)."
