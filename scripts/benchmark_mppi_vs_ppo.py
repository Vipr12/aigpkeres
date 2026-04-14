"""
Head-to-head: MPPI (GRU + PPO proposal) vs PPO mean policy on the same fixed tracks.
"""
from __future__ import annotations

import argparse
import json
import statistics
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


def _bucket(d: float) -> str:
    if d < 0.4:
        return "easy"
    if d <= 0.7:
        return "medium"
    return "hard"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=100)
    ap.add_argument("--master-seed", type=int, default=12345)
    ap.add_argument("--difficulty", type=float, default=0.7)
    ap.add_argument("--ppo", type=str, default="log_dir/racing2/final_ppo_drone.pth")
    ap.add_argument("--dynamics", type=str, default="log_dir/dynamics_ckpt/gru_dynamics_best.pt")
    ap.add_argument("--out-json", type=str, default="log_dir/benchmark_mppi_vs_ppo.json")
    ap.add_argument("--stochastic-runs", type=int, default=3)
    ap.add_argument(
        "--use-env-backend",
        action="store_true",
        help="Step episodes via interface.env_backend.PybulletBackend (parity with direct env.step).",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(args.master_seed)
    tracks: list[dict] = []
    for i in range(args.tracks):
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
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    dyn = load_gru_dynamics(args.dynamics, device)
    pol = load_actor_critic(args.ppo, 36, 4, 0.6, device)
    ctrl = MPPIController(env, dyn, pol, RacingCost(), {"K": 100, "H": 10})
    backend = None
    if args.use_env_backend:
        from interface.env_backend import PybulletBackend

        backend = PybulletBackend(env, device=device)

    raw: dict[str, list] = {"mppi": [], "ppo": []}

    for run in range(args.stochastic_runs):
        for mi, method in enumerate(("mppi", "ppo")):
            use_m = method == "mppi"
            for ti, track in enumerate(tracks):
                np.random.seed(args.master_seed + run * 100000 + ti)
                if backend is not None:
                    res = ctrl.run_episode_backend(
                        backend,
                        reset_options={"track": track},
                        use_mppi=use_m,
                    )
                else:
                    res = ctrl.run_episode(
                        reset_options={"track": track},
                        use_mppi=use_m,
                    )
                res["track_index"] = ti
                res["run"] = run
                res["method"] = method
                res["bucket"] = _bucket(float(track.get("difficulty", args.difficulty)))
                raw[method].append(res)

    def summarize(rows: list[dict]) -> dict:
        n = len(rows)
        comp = sum(1 for r in rows if r["completed"])
        crash = sum(1 for r in rows if r["crashed"])
        gates = [r["gates_passed"] for r in rows]
        times_done = [r["time_steps"] for r in rows if r["completed"]]
        return {
            "n": n,
            "completion_rate": comp / max(n, 1),
            "crash_rate": crash / max(n, 1),
            "mean_gates_passed": float(np.mean(gates)) if gates else 0.0,
            "mean_lap_steps_completed": float(np.mean(times_done)) if times_done else float("nan"),
        }

    def by_bucket(rows: list[dict], bucket: str) -> dict:
        sub = [r for r in rows if r.get("bucket") == bucket]
        return summarize(sub)

    stats_out: dict = {"tracks": args.tracks, "difficulty": args.difficulty, "runs": {}}
    for method in ("mppi", "ppo"):
        per_run = []
        for run in range(args.stochastic_runs):
            sub = [r for r in raw[method] if r["run"] == run]
            per_run.append(summarize(sub))
        stats_out["runs"][method] = {
            "per_stochastic_run": per_run,
            "completion_mean_std": (
                statistics.mean(p["completion_rate"] for p in per_run),
                statistics.pstdev(p["completion_rate"] for p in per_run)
                if len(per_run) > 1
                else 0.0,
            ),
            "gates_mean_std": (
                statistics.mean(p["mean_gates_passed"] for p in per_run),
                statistics.pstdev(p["mean_gates_passed"] for p in per_run)
                if len(per_run) > 1
                else 0.0,
            ),
            "overall": summarize(raw[method]),
            "by_bucket": {
                b: by_bucket(raw[method], b) for b in ("easy", "medium", "hard")
            },
        }

    print("\n=== MPPI vs PPO benchmark ===")
    for m in ("mppi", "ppo"):
        o = stats_out["runs"][m]["overall"]
        cm, cs = stats_out["runs"][m]["completion_mean_std"]
        gm, gs = stats_out["runs"][m]["gates_mean_std"]
        print(
            f"{m.upper():4}  completion={o['completion_rate']:.3f}  "
            f"crash={o['crash_rate']:.3f}  gates={o['mean_gates_passed']:.2f}  "
            f"lap_steps_done={o['mean_lap_steps_completed']:.1f}"
        )
        print(f"      completion mean+/-std over runs: {cm:.3f} +/- {cs:.3f}")
        print(f"      gates mean+/-std over runs: {gm:.3f} +/- {gs:.3f}")

    mppi_o = stats_out["runs"]["mppi"]["overall"]
    ppo_o = stats_out["runs"]["ppo"]["overall"]
    m_cr = stats_out["runs"]["mppi"]["completion_mean_std"][0]
    p_cr = stats_out["runs"]["ppo"]["completion_mean_std"][0]
    lap_m = mppi_o["mean_lap_steps_completed"]
    lap_p = ppo_o["mean_lap_steps_completed"]
    lap_ok = (
        not (lap_m != lap_m or lap_p != lap_p)
        and lap_p > 0
        and lap_m > 0
        and (lap_p - lap_m) / lap_p >= 0.10
    )

    decision = "SHIP PPO, continue MPPI development"
    if m_cr - p_cr >= 0.05:
        decision = "SHIP MPPI"
    elif lap_ok and m_cr + 1e-6 >= p_cr:
        decision = "SHIP MPPI"
    print("\n--- Decision rule ---")
    print(
        "If MPPI completion rate > PPO by >=5%: SHIP MPPI.\n"
        "If MPPI lap time < PPO by >=10% with equal or better completion: SHIP MPPI.\n"
        "Otherwise: SHIP PPO, continue MPPI development.\n"
    )
    print("=>", decision)

    stats_out["raw_episodes"] = raw
    stats_out["decision"] = decision
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2, allow_nan=True)
    print("\nWrote", args.out_json)
    env.close()


if __name__ == "__main__":
    main()
