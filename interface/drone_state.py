"""
Unified drone state from MAVLink / simulator telemetry.

The racing PPO/MPPI stack expects a 36-D kinematic observation built elsewhere
(`perception.state_vector_adapter`). This dataclass holds raw telemetry fields.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# Flat layout for MAVLink-native bridge: pos(3) + vel(3) + quat wxyz(4) + ang_vel(3)
TELEMETRY_VECTOR_DIM = 13


@dataclass
class DroneState:
    """NED-style position/velocity when sourced from PX4/MAVSDK; quat wxyz."""

    position: np.ndarray  # [x, y, z] m, local NED origin
    velocity: np.ndarray  # [vx, vy, vz] m/s NED
    orientation: np.ndarray  # [qw, qx, qy, qz] body->NED or as provided by odometry
    angular_velocity: np.ndarray  # [wx, wy, wz] rad/s (body FRD typical)
    acceleration: np.ndarray  # [ax, ay, az] m/s^2 body FRD (IMU)
    timestamp_ms: int = 0
    # Optional metadata (filled by client)
    position_valid: bool = True
    attitude_valid: bool = True
    imu_valid: bool = False

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).reshape(3)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(3)
        self.orientation = np.asarray(self.orientation, dtype=np.float64).reshape(4)
        self.angular_velocity = np.asarray(self.angular_velocity, dtype=np.float64).reshape(3)
        self.acceleration = np.asarray(self.acceleration, dtype=np.float64).reshape(3)

    def to_telemetry_vector(self) -> np.ndarray:
        """13-D flat vector: pos, vel, quat wxyz, angular velocity."""
        return np.concatenate(
            [
                self.position,
                self.velocity,
                self.orientation,
                self.angular_velocity,
            ]
        ).astype(np.float32)

    @staticmethod
    def from_telemetry_vector(vec: np.ndarray) -> DroneState:
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if v.size < TELEMETRY_VECTOR_DIM:
            raise ValueError(f"Expected at least {TELEMETRY_VECTOR_DIM} values, got {v.size}")
        pos = v[0:3]
        vel = v[3:6]
        quat = v[6:10]
        w = v[10:13]
        return DroneState(
            position=pos,
            velocity=vel,
            orientation=quat,
            angular_velocity=w,
            acceleration=np.zeros(3),
            timestamp_ms=0,
        )
