"""
Evaluate a trained Stable-Baselines3 PPO checkpoint (vision + IMU, MultiInputPolicy).

Example:
  python test_racing.py --checkpoint log_dir/racing2/sb3_flythru_final.zip --episodes 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from aigp.racing_env_wrappers import FlattenRacingAction, VisionImuDictWrapper
from gym_pybullet_drones.envs.FlyThruGateAvitary import FlyThruGateAvitary
from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural
from gym_pybullet_drones.utils.enums import ActionType, ObservationType


def _make_eval_env(
    *,
    procedural: bool,
    gui: bool,
    difficulty: float,
    dr_enabled: bool,
    imu_noise_std: float,
):
    obs_t = ObservationType.RGB
    act_t = ActionType.RPM
    if procedural:
        base = FlyThruGateProcedural(
            gui=gui,
            obs=obs_t,
            act=act_t,
            record=False,
            verbose=gui,
            difficulty=difficulty,
            dr_enabled=dr_enabled,
        )
    else:
        base = FlyThruGateAvitary(
            gui=gui,
            obs=obs_t,
            act=act_t,
            record=False,
            verbose=gui,
        )
    env = VisionImuDictWrapper(base, imu_noise_std=imu_noise_std)
    return FlattenRacingAction(env)


def test() -> None:
    ap = argparse.ArgumentParser(description="Roll out SB3 vision+IMU policy on FlyThruGate")
    ap.add_argument(
        "--checkpoint",
        type=str,
        default="log_dir/racing2/sb3_flythru_final.zip",
        help="Path to sb3_ppo*.zip or sb3_flythru_final.zip",
    )
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument(
        "--fixed-track",
        action="store_true",
        help="Use fixed FlyThruGateAvitary layout (default is procedural random track)",
    )
    ap.add_argument("--difficulty", type=float, default=0.35)
    ap.add_argument("--dr", action="store_true", help="Domain randomization (procedural only)")
    ap.add_argument("--imu-noise-std", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=50_000, help="Safety cap per episode")
    args = ap.parse_args()

    procedural = not args.fixed_track

    env = _make_eval_env(
        procedural=procedural,
        gui=args.gui,
        difficulty=args.difficulty,
        dr_enabled=args.dr,
        imu_noise_std=float(args.imu_noise_std),
    )
    try:
        model = PPO.load(args.checkpoint, env=env, print_system_info=False)
        for ep in range(int(args.episodes)):
            obs, _info = env.reset(seed=1000 + ep)
            ep_reward = 0.0
            steps = 0
            terminated = truncated = False
            while not (terminated or truncated) and steps < int(args.max_steps):
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _info = env.step(action)
                ep_reward += float(reward)
                steps += 1
            print(f"Episode {ep + 1}: steps={steps} return={ep_reward:.2f}")
    finally:
        env.close()


if __name__ == "__main__":
    test()
