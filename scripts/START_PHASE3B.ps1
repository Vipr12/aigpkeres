# Phase 3B quick start (PowerShell). Run from repo root or any path.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "== One-shot (no typing paths): ==" -ForegroundColor Cyan
Write-Host "     .\go.ps1" -ForegroundColor White
Write-Host ""

Write-Host "== Installing DCL deps (pip --user if needed) ==" -ForegroundColor Cyan
python scripts/launch_phase3b.py deps
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "== Optional manual steps ==" -ForegroundColor Green
Write-Host "1) Start PX4 SITL (MAVLink e.g. udpin://0.0.0.0:14540), e.g. PX4-Autopilot:" -ForegroundColor Yellow
Write-Host "     make px4_sitl gazebo"
Write-Host ""
Write-Host "2) Test link (5s telemetry):" -ForegroundColor Yellow
Write-Host "     python scripts/launch_phase3b.py test-mavlink --telemetry-seconds 5"
Write-Host ""
Write-Host "3) Race controller (needs SB3 .zip + GRU .pt checkpoints):" -ForegroundColor Yellow
Write-Host "     python scripts/launch_phase3b.py race --auto-checkpoints --diagnostics --max-duration 20"
Write-Host "   Or explicit paths:"
Write-Host "     python scripts/run_race_controller.py --ppo YOUR\best_model.zip --dynamics YOUR\gru_dynamics_best.pt --diagnostics"
Write-Host ""
Write-Host "If `yolo` is not found, add to PATH: $env:APPDATA\Python\Python312\Scripts" -ForegroundColor DarkGray
