# One double-click / one line: full Phase 3B smoke (deps, MAVLink if up, else PyBullet).
Set-Location $PSScriptRoot
python scripts\launch_one.py @args
exit $LASTEXITCODE
