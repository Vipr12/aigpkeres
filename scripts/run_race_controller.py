"""Launch ``RaceController`` against MAVSDK (PX4 SITL or DCL)."""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--connection", type=str, default="udpin://0.0.0.0:14540")
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--diagnostics", action="store_true")
    ap.add_argument("--log", type=str, default="log_dir/race_controller_diag.json")
    ap.add_argument("--ppo", type=str, default="log_dir/racing2/final_ppo_drone.pth")
    ap.add_argument("--dynamics", type=str, default="log_dir/dynamics_ckpt/gru_dynamics_best.pt")
    ap.add_argument("--max-duration", type=float, default=30.0)
    args = ap.parse_args()

    from interface.race_controller import RaceController

    cfg = {
        "connection_string": args.connection,
        "command_rate_hz": args.rate,
        "ppo_policy_path": args.ppo,
        "dynamics_model_path": args.dynamics,
        "use_mppi": True,
        "max_duration_s": args.max_duration,
    }
    rc = RaceController(cfg)

    async def _go() -> None:
        if args.diagnostics:
            await rc.run_with_diagnostics(log_path=args.log)
        else:
            await rc.run()

    asyncio.run(_go())


if __name__ == "__main__":
    main()
