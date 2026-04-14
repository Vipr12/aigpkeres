"""
Build 36-D kinematic racing observations matching ``FlyThruGateProcedural._computeObs``.

Layout (see ``planning.costs.position_from_obs_and_corners``):
  [vx, vy, vz (3), R flat row-major (9), gateA rel corners (12), gateB rel corners (12)]
"""
from __future__ import annotations

import numpy as np

from interface.drone_state import DroneState
from interface.mavsdk_types import quat_wxyz_to_rotmat

RACING_KIN_DIM = 36


def build_kin_observation(
    drone: DroneState,
    gate_a_corners_world: np.ndarray,
    gate_b_corners_world: np.ndarray,
) -> np.ndarray:
    """
    ``gate_*_corners_world``: each [4, 3] in racing world frame (z up), corner order 0..3
    matching ``racing_setup[gate][1..4]`` ordering used in the env.
    """
    pos = np.asarray(drone.position, dtype=np.float64).reshape(3)
    vel = np.asarray(drone.velocity, dtype=np.float64).reshape(3)
    q = np.asarray(drone.orientation, dtype=np.float64).reshape(4)
    R = quat_wxyz_to_rotmat(q).reshape(-1)
    obs: list[float] = []
    obs.extend(vel.tolist())
    obs.extend(R.tolist())
    for corners in (gate_a_corners_world, gate_b_corners_world):
        c = np.asarray(corners, dtype=np.float64).reshape(4, 3)
        for k in range(4):
            rel = c[k] - pos
            obs.extend(rel.tolist())
    obs = obs[:RACING_KIN_DIM]
    while len(obs) < RACING_KIN_DIM:
        obs.append(0.0)
    return np.asarray(obs, dtype=np.float32).reshape(1, RACING_KIN_DIM)


def build_kin_observation_from_pybullet_state(
    state20: np.ndarray, racing_setup: dict, next_indices: tuple[int, int]
) -> np.ndarray:
    """
    ``state20``: BaseAviary state vector (pos, quat, rpy, vel, ang_v, last_action).
    ``next_indices``: two gate indices for lookahead (pad with last if needed).
    """
    pos = state20[:3]
    vel = state20[13:16]
    quat = state20[3:7]
    drone = DroneState(
        position=pos,
        velocity=vel,
        orientation=quat,
        angular_velocity=state20[16:19],
        acceleration=np.zeros(3),
        timestamp_ms=0,
    )
    ia, ib = int(next_indices[0]), int(next_indices[1])

    def corners_for(idx: int) -> np.ndarray:
        rs = racing_setup[idx]
        return np.stack([np.asarray(rs[k], dtype=np.float64) for k in range(1, 5)], axis=0)

    ca = corners_for(ia)
    cb = corners_for(ib)
    return build_kin_observation(drone, ca, cb)
