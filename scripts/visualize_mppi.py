"""Plot one MPPI planning step: K sampled trajectories + weighted mean (x-y)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural
from gym_pybullet_drones.utils.enums import ActionType, ObservationType
from gym_pybullet_drones.utils.procedural_track import make_straight_track
from planning.costs import (
    RacingCost,
    gate_tensors_from_racing_setup,
    position_from_obs_and_corners,
)
from planning.loaders import load_actor_critic, load_gru_dynamics
from planning.mppi import MPPIPlanner, rollout_dynamics_batched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ppo",
        type=str,
        default="log_dir/racing2/final_ppo_drone.pth",
        help="Exported ActorCritic .pth (policy_arch=sb3_compat) or SB3 .zip checkpoint",
    )
    ap.add_argument("--dynamics", type=str, default="log_dir/dynamics_ckpt/gru_dynamics_best.pt")
    ap.add_argument("--out", type=str, default="log_dir/mppi_viz.png")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dyn = load_gru_dynamics(args.dynamics, device)
    pol = load_actor_critic(args.ppo, 36, 4, 0.6, device)
    cost_fn = RacingCost()
    planner = MPPIPlanner(dyn, pol, cost_fn, device=device)

    env = FlyThruGateProcedural(
        gui=False,
        obs=ObservationType.KIN,
        act=ActionType.RPM,
        difficulty=0.0,
        dr_enabled=False,
    )
    track = make_straight_track(6, spacing=4.0)
    obs, info = env.reset(options={"track": track})
    st = torch.from_numpy(obs.reshape(1, -1)).float().to(device)
    gates = gate_tensors_from_racing_setup(env.racing_setup, device=device)
    ng = int(info["next_gate_idx"])
    corners_next = gates["corners"][ng]

    K, H = planner.K, planner.H
    with torch.no_grad():
        a0 = pol.mean_action(st).view(-1)
        mean_seq = a0.view(1, -1).expand(H, -1)
        noise = torch.randn(K, H, planner.action_dim, device=device, dtype=torch.float32)
        actions = torch.clamp(
            mean_seq.view(1, H, -1) + planner.sigma * noise, planner.action_low, planner.action_high
        )
        s0 = st.expand(K, -1)
        h0 = torch.zeros(K, dyn.hidden_size, device=device, dtype=torch.float32)
        pred_states, _ = rollout_dynamics_batched(dyn, s0, actions, h0)

        lam = max(planner.temperature, 1e-6)

        def vf(s_last):
            return pol.value(s_last)

        costs = cost_fn(pred_states, actions, gates, ng, value_fn=vf)
        w = torch.softmax(-costs / lam, dim=0).view(K, 1, 1)
        weighted = (w * pred_states).sum(dim=0)

    def xy_from_states(sts):
        pos = position_from_obs_and_corners(sts, corners_next)
        return pos[..., 0].cpu().numpy(), pos[..., 1].cpu().numpy()

    plt.figure(figsize=(7, 7))
    centers = gates["centers"].cpu().numpy()
    plt.plot(centers[:, 0], centers[:, 1], "ko", markersize=6, label="gate centers")
    for k in range(K):
        xs, ys = xy_from_states(pred_states[k : k + 1])
        plt.plot(xs[0], ys[0], "-", color="steelblue", alpha=0.15, linewidth=0.8)
    wx, wy = xy_from_states(weighted.unsqueeze(0))
    plt.plot(wx[0], wy[0], "-", color="crimson", linewidth=2.5, label="weighted mean traj")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title("MPPI sampled trajectories (x-y from obs decode)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=140, bbox_inches="tight")
    print("Saved", args.out)
    plt.close()
    env.close()


if __name__ == "__main__":
    main()
