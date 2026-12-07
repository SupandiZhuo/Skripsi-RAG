$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
Write-Host 'Building and starting the app with Gemini.'
& docker compose up -d --build --wait app
if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed (exit $LASTEXITCODE)." }
Write-Host 'App ready. Open http://localhost:8501 (or your configured APP_PORT) and enter your Gemini API key in Settings.'
