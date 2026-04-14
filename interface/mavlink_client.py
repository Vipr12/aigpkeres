"""
MAVLink / MAVSDK-Python client for DCL-style simulators and PX4 SITL.

Requires: pip install mavsdk

PX4 SITL: use ``udpin://0.0.0.0:14540`` (MAVSDK 3.x; ``udp://`` is deprecated).
"""
from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from interface.drone_state import DroneState, TELEMETRY_VECTOR_DIM
from interface.mavsdk_types import quat_normalize_wxyz

try:
    from mavsdk import System
    from mavsdk.offboard import AttitudeRate, PositionNedYaw, VelocityNedYaw

    _MAVSDK_AVAILABLE = True
except ImportError:
    System = None  # type: ignore[misc, assignment]
    AttitudeRate = PositionNedYaw = VelocityNedYaw = None  # type: ignore[misc, assignment]
    _MAVSDK_AVAILABLE = False


def _require_mavsdk() -> None:
    if not _MAVSDK_AVAILABLE or System is None:
        raise ImportError(
            "mavsdk is not installed. Install with: pip install mavsdk"
        )


class MAVLinkClient:
    """
    Async MAVSDK client: telemetry cache, attitude commands, optional camera hook.
    """

    def __init__(
        self,
        connection_string: str = "udpin://0.0.0.0:14540",
        command_rate_hz: float = 50.0,
        heartbeat_hz: float = 2.5,
        thrust_hover: float = 0.5,
        rate_scale_rad_per_norm: float = 1.5,
    ):
        _require_mavsdk()
        self.connection_string = connection_string
        self.command_rate_hz = float(command_rate_hz)
        self.heartbeat_interval_s = 1.0 / max(float(heartbeat_hz), 0.5)
        self.thrust_hover_default = float(np.clip(thrust_hover, 0.0, 1.0))
        self.rate_scale_rad_per_norm = float(rate_scale_rad_per_norm)

        self._drone: Any = System()
        self._connected = False
        self._tasks: list[asyncio.Task[Any]] = []
        self._shutdown = asyncio.Event()
        self._offboard_started = False

        # Latest telemetry cache (filled by background tasks)
        self._pv_lock = asyncio.Lock()
        self._latest_pv: Any | None = None
        self._latest_att_quat: Any | None = None
        self._latest_imu: Any | None = None
        self._latest_odom: Any | None = None
        self._last_telemetry_mono: float = 0.0
        self._roundtrip_ms_samples: deque[float] = deque(maxlen=256)

        # Camera: inject real source with set_camera_frame_provider
        self._camera_provider: Callable[[], np.ndarray] | None = None

    def set_camera_frame_provider(self, fn: Callable[[], np.ndarray] | None) -> None:
        """Sync callable returning RGB uint8 [H,W,3]; used by get_camera_frame."""
        self._camera_provider = fn

    async def connect(self, timeout_s: float = 10.0) -> None:
        """Connect and wait until system is discovered and connected."""
        await self._drone.connect(system_address=self.connection_string)
        t0 = time.monotonic()
        async for state in self._drone.core.connection_state():
            if state.is_connected:
                self._connected = True
                break
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(
                    f"No MAVLink connection within {timeout_s}s on {self.connection_string}"
                )

        self._shutdown.clear()
        self._tasks.append(asyncio.create_task(self._loop_position_velocity()))
        self._tasks.append(asyncio.create_task(self._loop_attitude_quaternion()))
        self._tasks.append(asyncio.create_task(self._loop_imu()))
        self._tasks.append(asyncio.create_task(self._loop_odometry_optional()))
        self._tasks.append(asyncio.create_task(self._heartbeat_loop()))

        # Wait briefly for first samples
        await asyncio.sleep(0.5)

    async def close(self) -> None:
        self._shutdown.set()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._offboard_started:
            try:
                await self._drone.offboard.stop()
            except Exception:
                pass
            self._offboard_started = False
        self._connected = False

    async def _loop_position_velocity(self) -> None:
        try:
            async for pv in self._drone.telemetry.position_velocity_ned():
                if self._shutdown.is_set():
                    break
                async with self._pv_lock:
                    self._latest_pv = pv
        except asyncio.CancelledError:
            raise

    async def _loop_attitude_quaternion(self) -> None:
        try:
            async for q in self._drone.telemetry.attitude_quaternion():
                if self._shutdown.is_set():
                    break
                async with self._pv_lock:
                    self._latest_att_quat = q
        except asyncio.CancelledError:
            raise

    async def _loop_imu(self) -> None:
        try:
            async for imu in self._drone.telemetry.imu():
                if self._shutdown.is_set():
                    break
                async with self._pv_lock:
                    self._latest_imu = imu
        except asyncio.CancelledError:
            raise

    async def _loop_odometry_optional(self) -> None:
        """Odometry may be unavailable in some builds; ignore errors."""
        try:
            async for odom in self._drone.telemetry.odometry():
                if self._shutdown.is_set():
                    break
                async with self._pv_lock:
                    self._latest_odom = odom
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _heartbeat_loop(self) -> None:
        """Keep client activity; MAVSDK also sends GCS heartbeat internally."""
        try:
            while not self._shutdown.is_set():
                await asyncio.sleep(self.heartbeat_interval_s)
                if self._shutdown.is_set():
                    break
                # MAVSDK maintains GCS heartbeat; this loop keeps asyncio activity.
                pass
        except asyncio.CancelledError:
            raise

    async def get_telemetry(self) -> DroneState:
        """Fuse latest cached telemetry into DroneState (NED position/velocity)."""
        async with self._pv_lock:
            pv = self._latest_pv
            aq = self._latest_att_quat
            imu = self._latest_imu
            odom = self._latest_odom

        pos = np.zeros(3, dtype=np.float64)
        vel = np.zeros(3, dtype=np.float64)
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        ang = np.zeros(3, dtype=np.float64)
        acc = np.zeros(3, dtype=np.float64)
        ts_ms = int(time.time() * 1000)

        if pv is not None:
            pos = np.array(
                [pv.position.north_m, pv.position.east_m, pv.position.down_m],
                dtype=np.float64,
            )
            vel = np.array(
                [pv.velocity.north_m_s, pv.velocity.east_m_s, pv.velocity.down_m_s],
                dtype=np.float64,
            )

        if aq is not None:
            quat = quat_normalize_wxyz(
                np.array([aq.w, aq.x, aq.y, aq.z], dtype=np.float64)
            )

        if imu is not None:
            acc = np.array(
                [
                    imu.acceleration_frd.forward_m_s2,
                    imu.acceleration_frd.right_m_s2,
                    imu.acceleration_frd.down_m_s2,
                ],
                dtype=np.float64,
            )
            ang = np.array(
                [
                    imu.angular_velocity_frd.forward_rad_s,
                    imu.angular_velocity_frd.right_rad_s,
                    imu.angular_velocity_frd.down_rad_s,
                ],
                dtype=np.float64,
            )

        if odom is not None and hasattr(odom, "angular_velocity_body"):
            try:
                b = odom.angular_velocity_body
                ang = np.array([b.x_rad_s, b.y_rad_s, b.z_rad_s], dtype=np.float64)
            except Exception:
                pass

        self._last_telemetry_mono = time.monotonic()
        return DroneState(
            position=pos,
            velocity=vel,
            orientation=quat,
            angular_velocity=ang,
            acceleration=acc,
            timestamp_ms=ts_ms,
            position_valid=pv is not None,
            attitude_valid=aq is not None,
            imu_valid=imu is not None,
        )

    async def get_camera_frame(self) -> np.ndarray:
        """
        Latest RGB frame [H,W,3] uint8. Placeholder if no provider set.
        """
        if self._camera_provider is not None:
            frame = self._camera_provider()
            return np.asarray(frame, dtype=np.uint8)
        return np.zeros((480, 640, 3), dtype=np.uint8)

    async def arm(self) -> None:
        await self._drone.action.arm()

    async def takeoff(self) -> None:
        await self._drone.action.takeoff()

    async def land(self) -> None:
        await self._drone.action.land()

    async def enter_offboard(self) -> None:
        """
        Prime offboard with a neutral setpoint and start offboard mode.
        Call after arm + optional takeoff.
        """
        if self._offboard_started:
            return
        await self._drone.offboard.set_velocity_ned(VelocityNedYaw(0.0, 0.0, 0.0, 0.0))
        await self._drone.offboard.start()
        self._offboard_started = True

    async def exit_offboard(self) -> None:
        if not self._offboard_started:
            return
        await self._drone.offboard.stop()
        self._offboard_started = False

    async def send_attitude_command(
        self,
        thrust: float,
        body_rates: np.ndarray,
    ) -> None:
        """
        Offboard attitude rate command. thrust in [0,1]; body_rates [wx,wy,wz] rad/s
        from normalized [-1,1] policy output scaled by rate_scale.
        """
        t0 = time.perf_counter()
        if not self._offboard_started:
            await self.enter_offboard()
        br = np.asarray(body_rates, dtype=np.float64).reshape(3)
        # Policy uses [-1,1] -> scale to rad/s
        wx, wy, wz = br * self.rate_scale_rad_per_norm
        thr = float(np.clip(thrust, 0.0, 1.0))
        # MAVSDK expects deg/s for attitude rate API
        await self._drone.offboard.set_attitude_rate(
            AttitudeRate(
                float(math.degrees(wx)),
                float(math.degrees(wy)),
                float(math.degrees(wz)),
                thr,
            )
        )
        self._roundtrip_ms_samples.append((time.perf_counter() - t0) * 1000.0)

    async def send_position_command(
        self,
        position: np.ndarray,
        velocity: np.ndarray | None = None,
        yaw_deg: float | None = None,
    ) -> None:
        """SET_POSITION_TARGET-style via offboard position NED."""
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        vel = (
            np.asarray(velocity, dtype=np.float64).reshape(3)
            if velocity is not None
            else np.zeros(3)
        )
        if not self._offboard_started:
            await self.enter_offboard()
        y = 0.0 if yaw_deg is None else float(yaw_deg)
        pny = PositionNedYaw(float(pos[0]), float(pos[1]), float(pos[2]), y)
        vny = VelocityNedYaw(float(vel[0]), float(vel[1]), float(vel[2]), y)
        await self._drone.offboard.set_position_velocity_ned(pny, vny)

    def get_state_vector(self, state: DroneState | None = None) -> np.ndarray:
        """
        13-D telemetry bridge (not the 36-D racing kin obs).
        Use StateVectorAdapter for PPO/MPPI racing layout.
        """
        if state is None:
            raise RuntimeError("Pass DroneState from await get_telemetry()")
        return state.to_telemetry_vector()

    def get_roundtrip_stats_ms(self) -> dict[str, float]:
        if not self._roundtrip_ms_samples:
            return {"mean_ms": 0.0, "max_ms": 0.0, "n": 0.0}
        arr = np.array(self._roundtrip_ms_samples, dtype=np.float64)
        return {"mean_ms": float(arr.mean()), "max_ms": float(arr.max()), "n": float(len(arr))}
