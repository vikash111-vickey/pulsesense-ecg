# Start PulseSense FastAPI backend + Next.js production server for local or HTTPS proxy testing.
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 3000
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "Starting PulseSense FastAPI backend on http://127.0.0.1:$BackendPort ..."
$api = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "$BackendPort" -PassThru

Write-Host "Starting PulseSense Next.js frontend on http://127.0.0.1:$FrontendPort ..."
$web = Start-Process -FilePath "npm.cmd" -ArgumentList "--prefix", "frontend", "run", "start", "--", "-p", "$FrontendPort" -PassThru

Write-Host ""
Write-Host "Both servers started."
Write-Host "For phone testing (Live Listen / Camera PPG / Web Bluetooth), expose port $FrontendPort over HTTPS:"
Write-Host "  Option A (Caddy LAN HTTPS): caddy run --config deploy/Caddyfile"
Write-Host "  Option B (Quick tunnel):    cloudflared tunnel --url http://127.0.0.1:$FrontendPort"
Write-Host ""
Write-Host "Press Enter to stop both servers..."
Read-Host | Out-Null

Stop-Process -Id $web.Id -ErrorAction SilentlyContinue
Stop-Process -Id $api.Id -ErrorAction SilentlyContinue
