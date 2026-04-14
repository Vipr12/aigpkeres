"""Run MPPI-only episodes on a straight synthetic track; report completion rate."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural
from gym_pybullet_drones.utils.enums import ActionType, ObservationType
from gym_pybullet_drones.utils.procedural_track import make_straight_track
from planning.costs import RacingCost
from planning.loaders import load_actor_critic, load_gru_dynamics
from planning.mppi_controller import MPPIController


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--ppo", type=str, default="log_dir/racing2/final_ppo_drone.pth")
    ap.add_argument("--dynamics", type=str, default="log_dir/dynamics_ckpt/gru_dynamics_best.pt")
    args = ap.parse_args()

    env = FlyThruGateProcedural(
        gui=False,
        obs=ObservationType.KIN,
        act=ActionType.RPM,
        difficulty=0.0,
        dr_enabled=False,
    )
    track = make_straight_track(3, spacing=5.0)
    dyn = load_gru_dynamics(args.dynamics, "cuda" if __import__("torch").cuda.is_available() else "cpu")
    pol = load_actor_critic(args.ppo, 36, 4, 0.6, next(dyn.parameters()).device)
    ctrl = MPPIController(env, dyn, pol, RacingCost(), {"K": 64, "H": 10})

    ok = 0
    for ep in range(args.episodes):
        res = ctrl.run_episode(reset_options={"track": track}, use_mppi=True)
        if res["completed"]:
            ok += 1
        print(f"ep {ep+1}: completed={res['completed']} gates={res['gates_passed']} ret={res['total_return']:.2f}")
    print(f"\nCompletion rate: {ok}/{args.episodes} = {ok/args.episodes:.2f}")
    env.close()


if __name__ == "__main__":
    main()
