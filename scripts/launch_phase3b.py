"""
Phase 3B launcher: install deps, smoke-test MAVLink, or run race controller.

Examples:
  python scripts/launch_phase3b.py deps
  python scripts/launch_phase3b.py test-mavlink
  python scripts/launch_phase3b.py race --auto-checkpoints --diagnostics --max-duration 20
  python scripts/launch_phase3b.py race --ppo path/to/model.zip --dynamics log_dir/dynamics_ckpt/gru_dynamics_best.pt
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _find_first(globs: list[str]) -> Path | None:
    for pattern in globs:
        for p in sorted(_ROOT.glob(pattern), key=lambda x: x.stat().st_mtime if x.is_file() else 0, reverse=True):
            if p.is_file():
                return p
    return None


def cmd_deps() -> int:
    req = _ROOT / "requirements-dcl.txt"
    if not req.is_file():
        print("Missing requirements-dcl.txt")
        return 1
    # Prefer --user on Windows when upgrading cv2/torch hits WinError 5 on Program Files Python.
    for extra in ([], ["--user"]):
        cmd = [sys.executable, "-m", "pip", "install", "-r", str(req), *extra]
        print("Running:", " ".join(cmd))
        r = subprocess.run(cmd, cwd=str(_ROOT))
        if r.returncode == 0:
            return 0
        if extra:
            return int(r.returncode)
        print("Retrying with --user ...")
    return 1


def cmd_test_mavlink(extra: list[str]) -> int:
    script = _ROOT / "scripts" / "test_mavsdk_link.py"
    r = subprocess.run([sys.executable, str(script), *extra], cwd=str(_ROOT))
    return int(r.returncode)


def cmd_race(ns: argparse.Namespace) -> int:
    ppo = ns.ppo
    dyn = ns.dynamics
    if ns.auto_checkpoints:
        ppo = ppo or str(
            _find_first(
                [
                    "log_dir/**/*.zip",
                    "log_dir/**/*.pth",
                ]
            )
            or ""
        )
        dyn = dyn or str(_find_first(["log_dir/dynamics_ckpt/**/*.pt", "log_dir/**/gru_dynamics*.pt"]) or "")
        if not ppo or not Path(ppo).is_file():
            print(
                "No PPO checkpoint found under log_dir. Train first, e.g.:\n"
                "  python train_racing.py --log-dir log_dir/racing_sb3 --num-envs 4\n"
                "Then pass --ppo path/to/best_model.zip"
            )
            return 1
        if not dyn or not Path(dyn).is_file():
            print(
                "No dynamics checkpoint found. Train first:\n"
                "  python train_dynamics.py\n"
                "Then pass --dynamics log_dir/dynamics_ckpt/gru_dynamics_best.pt"
            )
            return 1
        print(f"Using --ppo {ppo}")
        print(f"Using --dynamics {dyn}")

    script = _ROOT / "scripts" / "run_race_controller.py"
    args = [
        sys.executable,
        str(script),
        "--connection",
        ns.connection,
        "--rate",
        str(ns.rate),
        "--max-duration",
        str(ns.max_duration),
        "--ppo",
        ppo,
        "--dynamics",
        dyn,
    ]
    if ns.diagnostics:
        args.append("--diagnostics")
        args.extend(["--log", ns.log])
    r = subprocess.run(args, cwd=str(_ROOT))
    return int(r.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch Phase 3B (DCL / MAVLink stack)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("deps", help="pip install -r requirements-dcl.txt")

    p_test = sub.add_parser("test-mavlink", help="MAVSDK connect smoke test (needs SITL on UDP)")
    p_test.add_argument("--connection", default="udpin://0.0.0.0:14540")
    p_test.add_argument("--telemetry-seconds", type=float, default=0.0)
    p_test.add_argument("--rate-hz", type=float, default=20.0)

    p_race = sub.add_parser("race", help="Run race controller (needs PX4 SITL + checkpoints)")
    p_race.add_argument("--connection", default="udpin://0.0.0.0:14540")
    p_race.add_argument("--rate", type=float, default=50.0)
    p_race.add_argument("--max-duration", type=float, default=30.0)
    p_race.add_argument("--diagnostics", action="store_true")
    p_race.add_argument("--log", default="log_dir/race_controller_diag.json")
    p_race.add_argument("--ppo", default="")
    p_race.add_argument("--dynamics", default="")
    p_race.add_argument(
        "--auto-checkpoints",
        action="store_true",
        help="Pick newest .zip/.pth under log_dir for PPO and dynamics .pt if present",
    )

    ns = ap.parse_args()
    if ns.cmd == "deps":
        raise SystemExit(cmd_deps())
    if ns.cmd == "test-mavlink":
        extra = ["--connection", ns.connection]
        if ns.telemetry_seconds > 0:
            extra.extend(
                [
                    "--telemetry-seconds",
                    str(ns.telemetry_seconds),
                    "--rate-hz",
                    str(ns.rate_hz),
                ]
            )
        else:
            extra.append("--connect-only")
        raise SystemExit(cmd_test_mavlink(extra))
    if ns.cmd == "race":
        raise SystemExit(cmd_race(ns))
    raise SystemExit(1)


if __name__ == "__main__":
    main()
