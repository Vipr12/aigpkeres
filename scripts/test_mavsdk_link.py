"""
Smoke tests for MAVSDK link (PX4 SITL or DCL sim).

Examples:
  python scripts/test_mavsdk_link.py --connect-only
  python scripts/test_mavsdk_link.py --telemetry-seconds 10 --rate-hz 50
  python scripts/test_mavsdk_link.py --hover-test  # arms, offboard, hover thrust
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


async def _run_connect(connection_string: str, timeout_s: float) -> None:
    from interface.mavlink_client import MAVLinkClient

    client = MAVLinkClient(connection_string=connection_string)
    t0 = time.monotonic()
    await client.connect(timeout_s=timeout_s)
    print(f"Connected in {time.monotonic() - t0:.2f}s on {connection_string}")
    await client.close()


async def _run_telemetry(
    connection_string: str, duration_s: float, print_hz: float
) -> None:
    from interface.mavlink_client import MAVLinkClient

    client = MAVLinkClient(connection_string=connection_string)
    await client.connect()
    interval = 1.0 / max(print_hz, 1.0)
    t_end = time.monotonic() + duration_s
    last_print = 0.0
    n = 0
    while time.monotonic() < t_end:
        st = await client.get_telemetry()
        n += 1
        now = time.monotonic()
        if now - last_print >= interval:
            last_print = now
            print(
                f"pos={st.position} vel={st.velocity} quat={st.orientation} "
                f"w_valid={st.position_valid} att={st.attitude_valid} imu={st.imu_valid}"
            )
        await asyncio.sleep(0.001)
    print(f"Samples: {n} over {duration_s}s (~{n / max(duration_s, 1e-6):.1f} Hz)")
    await client.close()


async def _run_hover_test(connection_string: str, duration_s: float) -> None:
    """Arm, takeoff (PX4), enter offboard, send mild hover thrust."""
    from interface.mavlink_client import MAVLinkClient

    client = MAVLinkClient(connection_string=connection_string, thrust_hover=0.55)
    await client.connect()
    print("Arming...")
    await client._drone.action.arm()
    await asyncio.sleep(1.0)
    print("Takeoff...")
    await client._drone.action.takeoff()
    await asyncio.sleep(5.0)
    await client.enter_offboard()
    t_end = time.monotonic() + duration_s
    thrust = client.thrust_hover_default
    while time.monotonic() < t_end:
        await client.send_attitude_command(thrust, np.zeros(3, dtype=np.float32))
        st = await client.get_telemetry()
        print(f"down_m={st.position[2]:.2f} thrust={thrust:.2f}")
        await asyncio.sleep(1.0 / 50.0)
    print("Landing...")
    await client.exit_offboard()
    await client.land()
    await asyncio.sleep(3.0)
    await client.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--connection", type=str, default="udpin://0.0.0.0:14540")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--connect-only", action="store_true")
    ap.add_argument("--telemetry-seconds", type=float, default=0.0)
    ap.add_argument("--rate-hz", type=float, default=10.0)
    ap.add_argument("--hover-test", action="store_true")
    ap.add_argument("--hover-seconds", type=float, default=8.0)
    args = ap.parse_args()

    if args.connect_only:
        asyncio.run(_run_connect(args.connection, args.timeout))
    elif args.telemetry_seconds > 0:
        asyncio.run(
            _run_telemetry(args.connection, args.telemetry_seconds, args.rate_hz)
        )
    elif args.hover_test:
        asyncio.run(_run_hover_test(args.connection, args.hover_seconds))
    else:
        asyncio.run(_run_connect(args.connection, args.timeout))


if __name__ == "__main__":
    main()
