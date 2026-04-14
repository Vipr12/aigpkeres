"""Benchmark MPPI plan() latency (K=100, H=10) on GPU."""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural
from gym_pybullet_drones.utils.enums import ActionType, ObservationType
from gym_pybullet_drones.utils.procedural_track import make_straight_track
from planning.costs import RacingCost, gate_tensors_from_racing_setup
from planning.loaders import load_actor_critic, load_gru_dynamics
from planning.mppi import MPPIPlanner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", type=str, default="log_dir/racing2/final_ppo_drone.pth")
    ap.add_argument("--dynamics", type=str, default="log_dir/dynamics_ckpt/gru_dynamics_best.pt")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    dyn = load_gru_dynamics(args.dynamics, device)
    pol = load_actor_critic(args.ppo, 36, 4, 0.6, device)
    cost = RacingCost()
    planner = MPPIPlanner(dyn, pol, cost, device=device)

    env = FlyThruGateProcedural(
        gui=False,
        obs=ObservationType.KIN,
        act=ActionType.RPM,
        difficulty=0.0,
        dr_enabled=False,
    )
    track = make_straight_track(5, spacing=4.0)
    obs, info = env.reset(options={"track": track})
    st = torch.from_numpy(obs.reshape(1, -1)).float().to(device)
    gates = gate_tensors_from_racing_setup(env.racing_setup, device=device)
    ng = int(info["next_gate_idx"])

    for _ in range(args.warmup):
        planner.reset()
        planner.plan(st, None, gates, ng)

    times: list[float] = []
    for _ in range(args.iters):
        planner.reset()
        t0 = time.perf_counter()
        planner.plan(st, None, gates, ng)
        times.append((time.perf_counter() - t0) * 1000.0)

    print(
        f"plan() ms: mean={statistics.mean(times):.3f}  "
        f"median={statistics.median(times):.3f}  "
        f"p95={sorted(times)[int(0.95 * (len(times) - 1))]:.3f}"
    )
    env.close()


if __name__ == "__main__":
    main()
