$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
function Invoke-Compose {
    & docker compose @args
    if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed (exit $LASTEXITCODE). Inspect the output above." }
}
$timer = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host 'Stage 1/4: Build application image (Docker shows build/download progress).'
Invoke-Compose build app
Write-Host 'Stage 2/4: Start Ollama and wait for health check.'
Invoke-Compose up -d --wait ollama
Write-Host 'Stage 3/4: Prepare model — live elapsed time, download rate, layer ETA.'
Invoke-Compose run --rm --no-deps ollama-model
Write-Host 'Stage 4/4: Start app and verify cached model.'
Invoke-Compose up -d app
Invoke-Compose ps -a
Write-Host ("Startup commands finished in {0:hh\:mm\:ss}. Check app health before opening http://localhost:8501 (or APP_PORT)." -f $timer.Elapsed)
