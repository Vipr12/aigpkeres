# SB3 PPO: 4 parallel envs, PyBullet GUI on worker 0, 2-hour wall limit, procedural + DR.
# Double-click or: powershell -ExecutionPolicy Bypass -File scripts\SB3_GUI_4ENV_2H.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

python scripts\run_parallel_x4_with_viz.py `
  --gui `
  --num-envs 4 `
  --max-wall-seconds 7200 `
  --timesteps 2000000000 `
  --save-every 100000 `
  --viz-every 100000 `
  --run-name racing_sb3_gui_4env_2h `
  --difficulty 0.5 `
  --dashboard-refresh-sec 5

exit $LASTEXITCODE
