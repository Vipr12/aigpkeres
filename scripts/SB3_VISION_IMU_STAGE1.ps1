# SB3 PPO vision+IMU curriculum Stage 1 (easy warm-up).
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

python scripts\run_parallel_x4_with_viz.py `
  --gui `
  --timesteps 300000 `
  --n-steps 512 `
  --batch-size 128 `
  --learning-rate 0.0001 `
  --ent-coef 0.01 `
  --num-envs 1 `
  --difficulty 0.1 `
  --run-name vision_imu_stage1 `
  --seed 100 `
  --imu-noise-std 0.0 `
  --fresh `
  --dashboard-refresh-sec 5

exit $LASTEXITCODE
