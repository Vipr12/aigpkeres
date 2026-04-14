"""
Compare MPPI vs PPO under clean observations vs noisy gate-geometry block (vision proxy).

Configs (pybullet):
  A: MPPI, no observation noise (ceiling)
  B: MPPI, Gaussian noise on kin obs gate block (indices 12:36)
  C: PPO only, same noise as B
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural
from gym_pybullet_drones.utils.enums import ActionType, ObservationType
from gym_pybullet_drones.utils.procedural_track import TrackConfig, generate_track
from planning.costs import RacingCost
from planning.loaders import load_actor_critic, load_gru_dynamics
from planning.mppi_controller import MPPIController


def _summ(rows: list[dict]) -> dict:
    n = len(rows)
    comp = sum(1 for r in rows if r["completed"])
    crash = sum(1 for r in rows if r["crashed"])
    gates = [r["gates_passed"] for r in rows]
    times_done = [r["time_steps"] for r in rows if r["completed"]]
    plan_ms = [r.get("mean_planning_time_ms", 0.0) for r in rows]
    return {
        "n": n,
        "completion_rate": comp / max(n, 1),
        "crash_rate": crash / max(n, 1),
        "mean_gates_passed": float(np.mean(gates)) if gates else 0.0,
        "mean_lap_steps_completed": float(np.mean(times_done)) if times_done else float("nan"),
        "mean_planning_time_ms": float(np.mean(plan_ms)) if plan_ms else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=50)
    ap.add_argument("--master-seed", type=int, default=12345)
    ap.add_argument("--difficulty", type=float, default=0.5)
    ap.add_argument("--ppo", type=str, default="log_dir/racing2/final_ppo_drone.pth")
    ap.add_argument("--dynamics", type=str, default="log_dir/dynamics_ckpt/gru_dynamics_best.pt")
    ap.add_argument("--noise-std", type=float, default=0.08)
    ap.add_argument("--out-json", type=str, default="log_dir/benchmark_vision_loop.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.master_seed)
    tracks: list[dict] = []
    for _ in range(args.tracks):
        tr = generate_track(rng, args.difficulty, TrackConfig(), None)
        tr["difficulty"] = float(tr.get("difficulty", args.difficulty))
        tracks.append(tr)

    env = FlyThruGateProcedural(
        gui=False,
        obs=ObservationType.KIN,
        act=ActionType.RPM,
        difficulty=args.difficulty,
        dr_enabled=False,
    )
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dyn = load_gru_dynamics(args.dynamics, device)
    pol = load_actor_critic(args.ppo, 36, 4, 0.6, device)
    ctrl = MPPIController(env, dyn, pol, RacingCost(), {"K": 100, "H": 10})

    results: dict[str, list[dict]] = {"A_mppi_clean": [], "B_mppi_noisy": [], "C_ppo_noisy": []}

    for ti, track in enumerate(tracks):
        np.random.seed(args.master_seed + ti)
        seed_a = args.master_seed + ti * 3
        results["A_mppi_clean"].append(
            ctrl.run_episode(
                reset_options={"track": track},
                use_mppi=True,
                obs_gate_noise_std=0.0,
                obs_noise_seed=seed_a,
            )
        )
        ctrl.reset_hidden()
        results["B_mppi_noisy"].append(
            ctrl.run_episode(
                reset_options={"track": track},
                use_mppi=True,
                obs_gate_noise_std=args.noise_std,
                obs_noise_seed=seed_a + 1,
            )
        )
        ctrl.reset_hidden()
        results["C_ppo_noisy"].append(
            ctrl.run_episode(
                reset_options={"track": track},
                use_mppi=False,
                obs_gate_noise_std=args.noise_std,
                obs_noise_seed=seed_a + 2,
            )
        )
        ctrl.reset_hidden()

    summary = {k: _summ(v) for k, v in results.items()}
    a_cr = summary["A_mppi_clean"]["completion_rate"]
    b_cr = summary["B_mppi_noisy"]["completion_rate"]
    gap = (a_cr - b_cr) / max(a_cr, 1e-6)
    if gap <= 0.15:
        verdict = "VISION_PROXY_LOOP: noise impact within 15% completion vs clean MPPI."
    elif gap <= 0.30:
        verdict = "VISION_PROXY_LOOP: marginal; tune detector/EKF and costs."
    else:
        verdict = "VISION_PROXY_LOOP: large gap; reduce perception noise or improve robustness."

    out = {
        "tracks": args.tracks,
        "difficulty": args.difficulty,
        "noise_std": args.noise_std,
        "summary": summary,
        "verdict": verdict,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Vision-loop proxy benchmark (gate-block obs noise) ===")
    for k, s in summary.items():
        print(
            f"{k:16} completion={s['completion_rate']:.3f} crash={s['crash_rate']:.3f} "
            f"gates={s['mean_gates_passed']:.2f} plan_ms={s['mean_planning_time_ms']:.2f}"
        )
    print(verdict)


if __name__ == "__main__":
    main()
