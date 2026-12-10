# One-shot local bootstrap for Windows PowerShell.
#   powershell -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
param(
  [switch]$SkipBuild,
  [switch]$SkipSmoke,
  [int]$IndexWaitSeconds = 900
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "== Docker ==" -ForegroundColor Cyan
docker info --format "{{.ServerVersion}}" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Docker Desktop is not running." }

Write-Host "== Python venv ==" -ForegroundColor Cyan
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
  python -m venv .venv
}
& $python -m pip install --upgrade pip --quiet
& $python -m pip install -r requirements/dev.txt --quiet

Write-Host "== Environment ==" -ForegroundColor Cyan
if (-not (Test-Path ".env")) {
  Copy-Item ".env.example" ".env"
  Write-Host "Created .env from .env.example. Set LLM_PROVIDER/LLM_API_KEY for real answers." -ForegroundColor Yellow
}

Write-Host "== Compose ==" -ForegroundColor Cyan
if ($SkipBuild) {
  docker compose up -d
} else {
  docker compose up --build -d
}
if ($LASTEXITCODE -ne 0) { throw "docker compose up failed." }

if (-not $SkipSmoke) {
  Write-Host "== Smoke test ==" -ForegroundColor Cyan
  & $python scripts/smoke_test.py --wait-index $IndexWaitSeconds
  if ($LASTEXITCODE -ne 0) {
    Write-Host "Smoke test reported failures. Check: docker compose ps; docker compose logs --tail=100" -ForegroundColor Yellow
    exit $LASTEXITCODE
  }
}

Write-Host ""
Write-Host "UI        http://localhost:8000" -ForegroundColor Green
Write-Host "Docs      http://localhost:8000/docs" -ForegroundColor Green
Write-Host "Grafana   http://localhost:3000  (admin / ragops)" -ForegroundColor Green
Write-Host "HAProxy   http://localhost:8404/stats" -ForegroundColor Green
