$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
function Invoke-Compose {
    & docker compose @args
    if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed (exit $LASTEXITCODE). Inspect the output above." }
}
$timer = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host 'Building the application image.'
Invoke-Compose build app
Write-Host 'Starting the app and waiting for its health check.'
Invoke-Compose up -d --wait app
Invoke-Compose ps -a
Write-Host ("App ready after {0:hh\:mm\:ss}. Open http://localhost:8501 (or APP_PORT)." -f $timer.Elapsed)
