"""
Launch one SB3 training job with SubprocVecEnv (default 4 parallel envs, one shared model).

Optional: start the live GUI watcher in a second process for rank-0-style inspection.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=40000)
    ap.add_argument("--n-steps", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument(
        "--max-wall-seconds",
        type=float,
        default=None,
        help="Wall-clock training limit (pass large --timesteps); e.g. 7200 for 2 hours",
    )
    ap.add_argument(
        "--gui",
        action="store_true",
        help="PyBullet GUI on SubprocVecEnv worker 0 (train_racing.py --gui)",
    )
    ap.add_argument("--difficulty", type=float, default=0.5)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--viz-every", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument(
        "--dynamics-ckpt",
        type=str,
        default="log_dir/dynamics_ckpt/gru_dynamics_best.pt",
    )
    ap.add_argument("--procedural", action="store_true", default=True)
    ap.add_argument("--dr", action="store_true", default=True)
    ap.add_argument(
        "--run-name",
        type=str,
        default="racing_sb3_shared",
        help="Single run directory under log_dir/ (one shared model)",
    )
    ap.add_argument(
        "--with-gui-watcher",
        action="store_true",
        help="Also launch scripts/watch_racer_live.py for this run (second process)",
    )
    ap.add_argument(
        "--no-live-dashboard",
        action="store_true",
        help=(
            "Do not spawn live_training_dashboard.py (default: ON — updates "
            "log_dir/live_dashboard.png and live_dashboard.html)"
        ),
    )
    ap.add_argument(
        "--dashboard-refresh-sec",
        type=float,
        default=5.0,
        help="Refresh interval for live_training_dashboard.py (default: dashboard enabled)",
    )
    ap.add_argument(
        "--imu-noise-std",
        type=float,
        default=0.0,
        help="IMU noise std (Gaussian on each IMU scalar)",
    )
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="Delete log_dir/<run-name> before training (clean checkpoints / CSVs)",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    run_dir = root / "log_dir" / str(args.run_name)
    if args.fresh and run_dir.is_dir():
        print("[run_parallel] --fresh removing", run_dir)
        shutil.rmtree(run_dir, ignore_errors=True)

    cmd = [
        sys.executable,
        str(root / "train_racing.py"),
        "--timesteps",
        str(args.timesteps),
        "--n-steps",
        str(args.n_steps),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--ent-coef",
        str(args.ent_coef),
        "--num-envs",
        str(args.num_envs),
        "--difficulty",
        str(args.difficulty),
        "--save-every",
        str(args.save_every),
        "--viz-every",
        str(args.viz_every),
        "--viz-dynamics-ckpt",
        args.dynamics_ckpt,
        "--run-name",
        args.run_name,
        "--seed",
        str(args.seed),
    ]
    if args.procedural:
        cmd.append("--procedural")
    if args.dr:
        cmd.append("--dr")
    if args.gui:
        cmd.append("--gui")
    if args.max_wall_seconds is not None and args.max_wall_seconds > 0:
        cmd.extend(["--max-wall-seconds", str(args.max_wall_seconds)])
    cmd.extend(["--imu-noise-std", str(args.imu_noise_std)])

    train_p: subprocess.Popen | None = None
    dash_p: subprocess.Popen | None = None
    watch_p: subprocess.Popen | None = None
    try:
        print("Starting shared SB3 training:", " ".join(cmd))
        train_p = subprocess.Popen(cmd, cwd=str(root))

        if not args.no_live_dashboard:
            dash_cmd = [
                sys.executable,
                str(root / "scripts" / "live_training_dashboard.py"),
                "--runs-mode",
                "active",
                "--log-dir",
                "log_dir",
                "--out",
                "log_dir/live_dashboard.png",
                "--refresh-sec",
                str(args.dashboard_refresh_sec),
            ]
            html_path = (root / "log_dir" / "live_dashboard.png").with_suffix(".html")
            print("Starting live training dashboard:", " ".join(dash_cmd))
            print("Open:", html_path.resolve())
            dash_p = subprocess.Popen(dash_cmd, cwd=str(root))
            time.sleep(0.75)

        if args.with_gui_watcher:
            watch_cmd = [
                sys.executable,
                str(root / "scripts" / "watch_racer_live.py"),
                "--run-name",
                args.run_name,
                "--difficulty",
                str(args.difficulty),
            ]
            if args.dr:
                watch_cmd.append("--dr")
            print("Starting GUI watcher:", " ".join(watch_cmd))
            watch_p = subprocess.Popen(watch_cmd, cwd=str(root))

        assert train_p is not None
        train_exit = train_p.wait()
        print("Training process finished:", train_exit)
    finally:
        for p in (watch_p, dash_p):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    main()
