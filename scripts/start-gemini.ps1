$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:DOCKER_LLM_PROVIDER = 'gemini'
Write-Host 'Building and starting the app in Gemini mode (no Ollama provisioning).'
& docker compose up -d --build --no-deps app
if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed (exit $LASTEXITCODE)." }
Write-Host 'App startup requested. Open http://localhost:8501 (or your configured APP_PORT). Select Gemini and enter your API key in Settings.'
Write-Host 'Optional: docker compose stop ollama ollama-model (preserves downloaded models).'
