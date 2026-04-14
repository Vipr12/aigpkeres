"""
One-shot launcher: deps, PyBullet smoke, then short vision-proxy benchmark when weights exist.

MAVLink / PX4 race path is **off by default**. Enable only when you have a sim:

  set AIGP_USE_MAVLINK=1
  python scripts/launch_one.py

Env vars:
  AIGP_USE_MAVLINK=1     — probe MAVLink and run race controller if SITL + weights exist
  AIGP_CONNECTION=udpin://0.0.0.0:14540
  AIGP_RACE_SECONDS=25
  AIGP_SKIP_DEPS=1
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]


def _quiet_deps() -> None:
    if os.environ.get("AIGP_SKIP_DEPS", "").strip() in ("1", "true", "yes"):
        return
    req = _ROOT / "requirements-dcl.txt"
    if not req.is_file():
        return
    for extra in (["--user", "-q"], ["-q"]):
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", *extra, "-r", str(req)],
            cwd=str(_ROOT),
            capture_output=True,
        )
        if r.returncode == 0:
            return


def _discover_checkpoints() -> tuple[Path | None, Path | None]:
    """Newest PPO artifact (.zip preferred) and GRU dynamics .pt under repo (skip site-packages)."""

    def bad(p: Path) -> bool:
        s = str(p).lower()
        return "site-packages" in s or ".venv" in s or "__pycache__" in s

    zips = [p for p in _ROOT.rglob("*.zip") if p.is_file() and not bad(p)]

    def _ppo_rank(p: Path) -> tuple[float, float]:
        n = p.name.lower()
        pri = 0.0
        if "final" in n or "flythru_final" in n:
            pri += 4.0
        if "best" in n:
            pri += 2.0
        if "checkpoint" in n:
            pri += 1.0
        if "viz" in n:
            pri -= 3.0
        return (pri, p.stat().st_mtime)

    zips.sort(key=_ppo_rank, reverse=True)
    ppo = zips[0] if zips else None

    dyn: Path | None = None
    for name in ("gru_dynamics_best.pt", "gru_dynamics.pt"):
        found = [p for p in _ROOT.rglob(name) if p.is_file() and not bad(p)]
        if found:
            found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            dyn = found[0]
            break
    if dyn is None:
        pts = [p for p in _ROOT.rglob("*.pt") if p.is_file() and not bad(p) and "dynamics" in str(p).lower()]
        pts.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        dyn = pts[0] if pts else None

    return ppo, dyn


async def _mavlink_reachable(connection: str, timeout_s: float = 4.0) -> bool:
    try:
        from interface.mavlink_client import MAVLinkClient
    except ImportError:
        return False
    client: Any = None
    try:
        client = MAVLinkClient(connection_string=connection)
        await asyncio.wait_for(client.connect(timeout_s=timeout_s), timeout=timeout_s + 1.0)
        return True
    except Exception:
        return False
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass


def _smoke_pybullet() -> int:
    """No ML weights required — proves PyBullet env runs."""
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    import numpy as np
    from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural
    from gym_pybullet_drones.utils.enums import ActionType, ObservationType

    env = FlyThruGateProcedural(
        gui=False,
        obs=ObservationType.RGB,
        act=ActionType.RPM,
        difficulty=0.35,
        dr_enabled=False,
    )
    try:
        env.reset()
        for _ in range(15):
            env.step(np.zeros((1, 4), dtype=np.float32))
        print("[launch_one] PyBullet FlyThruGateProcedural smoke: OK")
        return 0
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()


def _run_sub(args: list[str]) -> int:
    print("[launch_one]", " ".join(args))
    return int(subprocess.run([sys.executable, *args], cwd=str(_ROOT)).returncode)


def main() -> int:
    os.chdir(_ROOT)
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

    print("== AIGP one-shot launch ==")
    _quiet_deps()

    conn = os.environ.get("AIGP_CONNECTION", "udpin://0.0.0.0:14540").strip()
    race_sec = float(os.environ.get("AIGP_RACE_SECONDS", "25"))
    use_mavlink = os.environ.get("AIGP_USE_MAVLINK", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    ppo, dyn = _discover_checkpoints()
    if ppo:
        print(f"[launch_one] PPO:  {ppo}")
    else:
        print("[launch_one] PPO:  (no .zip found — train or place SB3 checkpoint under log_dir/)")
    if dyn:
        print(f"[launch_one] Dyn:  {dyn}")
    else:
        print("[launch_one] Dyn:  (no gru_dynamics*.pt found)")

    mavlink_ok = False
    if use_mavlink:
        print(f"[launch_one] Probing MAVLink ({conn}) ...")
        mavlink_ok = asyncio.run(_mavlink_reachable(conn))
    else:
        print("[launch_one] MAVLink skipped (set AIGP_USE_MAVLINK=1 when PX4/SITL is available).")

    if mavlink_ok and ppo and dyn:
        print("[launch_one] MAVLink up + weights found → race controller (diagnostics)")
        return _run_sub(
            [
                str(_ROOT / "scripts" / "run_race_controller.py"),
                "--connection",
                conn,
                "--ppo",
                str(ppo),
                "--dynamics",
                str(dyn),
                "--diagnostics",
                "--max-duration",
                str(race_sec),
            ]
        )

    if use_mavlink and mavlink_ok and not (ppo and dyn):
        print("[launch_one] MAVLink OK but missing weights — skipping race (need .zip + .pt).")
    elif use_mavlink and not mavlink_ok:
        print("[launch_one] No MAVLink heartbeat (check SITL and AIGP_CONNECTION).")

    rc = _smoke_pybullet()
    if rc != 0:
        return rc

    if ppo and dyn:
        print("[launch_one] Running short vision-proxy benchmark (PyBullet) ...")
        return _run_sub(
            [
                str(_ROOT / "scripts" / "benchmark_vision_loop.py"),
                "--tracks",
                "4",
                "--ppo",
                str(ppo),
                "--dynamics",
                str(dyn),
                "--out-json",
                str(_ROOT / "log_dir" / "launch_one_benchmark.json"),
            ]
        )

    print("[launch_one] Done (no benchmark — install checkpoints when ready).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
