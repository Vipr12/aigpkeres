"""
Run staged SB3 curriculum for vision+IMU training.

Stages:
  1) Easy warm-up (1 env, low difficulty)
  2) Mid difficulty scale-up (4 envs)
  3) Full target difficulty (4 envs)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _stage_cfg(stage: int) -> dict[str, float | int | str]:
    if stage == 1:
        return dict(
            run_name="vision_imu_stage1",
            timesteps=300_000,
            num_envs=1,
            difficulty=0.10,
            n_steps=512,
            batch_size=128,
            learning_rate=1e-4,
            ent_coef=0.01,
        )
    if stage == 2:
        return dict(
            run_name="vision_imu_stage2",
            timesteps=1_000_000,
            num_envs=4,
            difficulty=0.25,
            n_steps=1024,
            batch_size=256,
            learning_rate=1e-4,
            ent_coef=0.005,
        )
    if stage == 3:
        return dict(
            run_name="vision_imu_stage3",
            timesteps=2_000_000,
            num_envs=4,
            difficulty=0.50,
            n_steps=2048,
            batch_size=256,
            learning_rate=8e-5,
            ent_coef=0.001,
        )
    raise ValueError(f"Unsupported stage: {stage}")


def _build_train_cmd(
    root: Path, cfg: dict[str, float | int | str], seed: int, *, gui: bool
) -> list[str]:
    cmd = [
        sys.executable,
        str(root / "train_racing.py"),
        "--imu-noise-std",
        "0.0",
        "--procedural",
        "--dr",
        "--timesteps",
        str(cfg["timesteps"]),
        "--num-envs",
        str(cfg["num_envs"]),
        "--difficulty",
        str(cfg["difficulty"]),
        "--n-steps",
        str(cfg["n_steps"]),
        "--batch-size",
        str(cfg["batch_size"]),
        "--learning-rate",
        str(cfg["learning_rate"]),
        "--ent-coef",
        str(cfg["ent_coef"]),
        "--run-name",
        str(cfg["run_name"]),
        "--seed",
        str(seed),
        "--save-every",
        "100000",
        "--viz-every",
        "0",
    ]
    if gui:
        cmd.append("--gui")
    return cmd


def _build_dashboard_cmd(root: Path, refresh_sec: float) -> list[str]:
    return [
        sys.executable,
        str(root / "scripts" / "live_training_dashboard.py"),
        "--runs-mode",
        "active",
        "--log-dir",
        "log_dir",
        "--out",
        "log_dir/live_dashboard.png",
        "--refresh-sec",
        str(refresh_sec),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--run-all", action="store_true", help="Run stage 1->2->3 sequentially")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument(
        "--no-live-dashboard",
        action="store_true",
        help="Do not spawn live_training_dashboard.py (default: dashboard ON; updates live_dashboard.png + .html)",
    )
    ap.add_argument("--dashboard-refresh-sec", type=float, default=5.0)
    ap.add_argument(
        "--gui",
        action="store_true",
        help="PyBullet GUI on worker 0 (forwarded to train_racing.py --gui)",
    )
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="Delete log_dir/<run_name> before training so checkpoints and CSVs start clean",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    stages = [1, 2, 3] if args.run_all else [int(args.stage)]

    for stage in stages:
        cfg = _stage_cfg(stage)
        train_cmd = _build_train_cmd(root, cfg, args.seed, gui=bool(args.gui))
        dash_p: subprocess.Popen | None = None
        try:
            print(f"[curriculum] stage {stage} -> {cfg['run_name']}")
            run_dir = root / "log_dir" / str(cfg["run_name"])
            if args.fresh and run_dir.is_dir():
                print(f"[curriculum] --fresh removing {run_dir}")
                shutil.rmtree(run_dir, ignore_errors=True)
            print("[curriculum] train:", " ".join(train_cmd))
            use_dashboard = not args.no_live_dashboard
            if use_dashboard:
                dash_cmd = _build_dashboard_cmd(root, args.dashboard_refresh_sec)
                html_path = (root / "log_dir" / "live_dashboard.png").with_suffix(".html")
                print("[curriculum] dashboard:", " ".join(dash_cmd))
                print(f"[curriculum] open in browser (cache-safe): {html_path.resolve()}")
                dash_p = subprocess.Popen(dash_cmd, cwd=str(root))
                time.sleep(0.75)

            rc = subprocess.call(train_cmd, cwd=str(root))
            if rc != 0:
                raise SystemExit(f"Stage {stage} failed with exit code {rc}")
        finally:
            if dash_p is not None and dash_p.poll() is None:
                dash_p.terminate()
                try:
                    dash_p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    dash_p.kill()

    print("[curriculum] complete")


if __name__ == "__main__":
    main()
