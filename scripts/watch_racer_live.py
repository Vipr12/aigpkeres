"""
Live GUI watcher for a training run.

Reloads the latest SB3 checkpoint (.zip) from a run directory and rolls out with the
same vision + IMU wrappers as train_racing.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stable_baselines3 import PPO as SB3PPO

from aigp.racing_env_wrappers import FlattenRacingAction, VisionImuDictWrapper
from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural
from gym_pybullet_drones.utils.enums import ActionType, ObservationType
from gym_pybullet_drones.utils.utils import sync


def _latest_sb3_zip(run_dir: Path) -> Path | None:
    cands = [p for p in run_dir.glob("sb3_ppo_*.zip") if p.is_file()]
    if not cands:
        fp = run_dir / "sb3_flythru_final.zip"
        return fp if fp.exists() else None
    return max(cands, key=lambda p: p.stat().st_mtime)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="racing_parallel_1")
    ap.add_argument("--difficulty", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--dr", action="store_true", help="Enable DR in watcher env")
    ap.add_argument("--sleep-if-missing", type=float, default=3.0)
    ap.add_argument("--imu-noise-std", type=float, default=0.0)
    args = ap.parse_args()

    run_dir = _ROOT / "log_dir" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    env = FlyThruGateProcedural(
        gui=True,
        obs=ObservationType.RGB,
        act=ActionType.RPM,
        difficulty=args.difficulty,
        dr_enabled=args.dr,
    )
    env = VisionImuDictWrapper(env, imu_noise_std=float(args.imu_noise_std))
    env = FlattenRacingAction(env)

    last_loaded: Path | None = None
    policy = None
    episode = 0
    while True:
        ckpt_zip = _latest_sb3_zip(run_dir)
        if ckpt_zip is None:
            print(f"[watch] no SB3 .zip yet in {run_dir}, waiting...")
            time.sleep(max(args.sleep_if_missing, 0.5))
            continue

        if last_loaded is None or ckpt_zip != last_loaded:
            print(f"[watch] loading: {ckpt_zip}")
            policy = SB3PPO.load(str(ckpt_zip), env=env, device="cpu", print_system_info=False)
            last_loaded = ckpt_zip

        obs, _ = env.reset(seed=args.seed + episode, options={})
        ep_reward = 0.0
        t0 = time.time()
        base = env.unwrapped
        max_steps = int((base.EPISODE_LEN_SEC + 20) * base.CTRL_FREQ)
        for i in range(max_steps):
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            env.render()
            sync(i, t0, base.CTRL_TIMESTEP)
            if terminated or truncated:
                break

        gates_passed = int(sum(getattr(base, "passing_flag", [])))
        num_gates = int(getattr(base, "num_gates", 0))
        print(
            f"[watch] ep={episode} reward={ep_reward:.2f} gates={gates_passed}/{num_gates} "
            f"loaded={last_loaded.name if last_loaded else 'none'}"
        )
        episode += 1


if __name__ == "__main__":
    main()
