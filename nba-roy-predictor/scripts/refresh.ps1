# Run the weekly ROY refresh with the project's virtual environment and
# append the output to logs/refresh.log. Used by the scheduled task
# (see register_task.ps1), but can also be run by hand.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$LogDir = Join-Path $ProjectRoot "logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null

$env:PYTHONIOENCODING = "utf-8"
Set-Location $ProjectRoot
& $Python -m roy.refresh *>&1 | Tee-Object -FilePath (Join-Path $LogDir "refresh.log") -Append
exit $LASTEXITCODE
