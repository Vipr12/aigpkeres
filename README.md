### Drone racing in gym-pybullet-drones using reinforcement learning
- In this project, I use reinforcement learning [PPO](https://github.com/nikhilbarhate99/PPO-PyTorch) to control drone fly through gates in [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones/)
- I refer paper [Reaching the Limit in Autonomous Racing](https://arxiv.org/abs/2310.10943) for the initial setting of reinforcement learning algorithm
#### 25/09/2024 Initial result
* I do initial experiments to figure out that does RL setting work in Gym Pybullet Drones environment (Updating)
* My current result have difficulty to pass 3rd gate (terminal gate), you can change this constrain during training or testing to improve the outcome [line](https://github.com/phuongboi/drone-racing-using-reinforcement-learning/blob/a7bdbb084cba42631ea18c7ed3a9d13d9e418437/gym_pybullet_drones/envs/FlyThruGateAvitary.py#L174). Many other factors need to tune to achieve better result.

##### Using CrazyFly(X type) with simple racing setting

![alt text](https://github.com/phuongboi/drone-racing-using-reinforcement-learning/blob/main/racing1.gif)

#### How to use
* Follow author's guide to install gym-pybullet-drones environment
* **Training (camera + IMU only):** `python train_racing.py` — Stable-Baselines3 **MultiInputPolicy** (onboard RGB + simulated 6-axis IMU). No privileged gate geometry in the policy input. Kinematic **MlpPolicy** training has been removed from this entry point.
* **Flags:** `--imu-noise-std` (Gaussian on IMU), `--num-envs 4`, `--procedural` / `--dr`, vision reward knobs `--vr-*` (see `train_racing.py --help`). SB3 `.zip` checkpoints are saved under `log_dir/<run_name>/`.
* **4 envs + GUI + 2h wall limit + live dashboard:** `powershell -ExecutionPolicy Bypass -File scripts/SB3_GUI_4ENV_2H.ps1` — `run_parallel_x4_with_viz.py` now starts `live_training_dashboard.py` by default (refreshes `log_dir/live_dashboard.png` and `log_dir/live_dashboard.html`; pass `--no-live-dashboard` to skip). Use `--fresh` on `run_parallel_x4_with_viz.py` or `run_vision_imu_curriculum.py` to delete `log_dir/<run_name>/` before training. Open `log_dir/live_dashboard.html` in a browser (auto-refreshing image). For a fixed glob instead, run the dashboard separately with `--runs-glob YOUR_RUN_NAME`.
* **Cleanup:** `python scripts/clean_artifacts.py` (caches / `tmp` / `results`); add `--purge-log-runs` to remove `log_dir/<run_name>/` folders. Infrequent scripts live under `scripts/archive/`.
* **Evaluate a vision+IMU SB3 checkpoint:** `python test_racing.py --checkpoint log_dir/<run>/sb3_flythru_final.zip --episodes 3` (optional `--gui`, `--fixed-track` for the fixed gate course)

### Phase 3B: DCL / MAVLink interface + vision (v0.6-mavlink-ready)
One-shot deps (retries with `pip --user` if permission errors): `python scripts/launch_phase3b.py deps`  
Or manually: `pip install -r requirements-dcl.txt` (MAVSDK, Ultralytics, OpenCV, Albumentations).
- **MAVLink client:** [`interface/mavlink_client.py`](interface/mavlink_client.py) — async telemetry, offboard attitude commands, camera placeholder.
- **Smoke test SITL:** `python scripts/test_mavsdk_link.py --connect-only` (default connection `udpin://0.0.0.0:14540`)
- **One-shot (no args):** `.\go.ps1` or `python scripts/launch_one.py` — deps, PyBullet smoke + short benchmark when weights exist (MAVLink off by default; use `AIGP_USE_MAVLINK=1` when PX4/SITL is up)
- **Gate data / detector:** [`perception/synthetic_data.py`](perception/synthetic_data.py), [`scripts/train_gate_detector.py`](scripts/train_gate_detector.py)
- **Tracker + kin adapter:** [`perception/gate_tracker.py`](perception/gate_tracker.py), [`perception/state_vector_adapter.py`](perception/state_vector_adapter.py)
- **Race loop (MAVSDK):** [`interface/race_controller.py`](interface/race_controller.py), `python scripts/run_race_controller.py --diagnostics --max-duration 15`
- **Pybullet backend parity:** `python scripts/benchmark_mppi_vs_ppo.py --tracks 2 --use-env-backend`
- **Vision proxy benchmark (noisy gate block):** `python scripts/benchmark_vision_loop.py --tracks 10`

### References
* https://github.com/utiasDSL/gym-pybullet-drones/
* https://github.com/nikhilbarhate99/PPO-PyTorch
* Schulman, John, et al. "Proximal policy optimization algorithms." arXiv preprint arXiv:1707.06347 (2017).
* Song, Yunlong, et al. "Reaching the limit in autonomous racing: Optimal control versus reinforcement learning." Science Robotics 8.82 (2023): eadg1462.
