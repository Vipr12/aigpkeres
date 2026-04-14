"""Quaternion and frame helpers for MAVLink / NED conventions."""
from __future__ import annotations

import math

import numpy as np


def quat_normalize_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return (q / n).astype(np.float64)


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Body (FRD) to NED rotation matrix R such that v_ned = R @ v_body."""
    qw, qx, qy, qz = quat_normalize_wxyz(q)
    # Standard Hamilton wxyz to rotation matrix (NED body FRD)
    return np.array(
        [
            [
                1 - 2 * (qy * qy + qz * qz),
                2 * (qx * qy - qz * qw),
                2 * (qx * qz + qy * qw),
            ],
            [
                2 * (qx * qy + qz * qw),
                1 - 2 * (qx * qx + qz * qz),
                2 * (qy * qz - qx * qw),
            ],
            [
                2 * (qx * qz - qy * qw),
                2 * (qy * qz + qx * qw),
                1 - 2 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix (SO3) to unit quaternion wxyz."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.trace(R)
    if t > 0.0:
        s = 0.5 / math.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / max(n, 1e-12)


def ned_to_racing_frame(
    pos_ned: np.ndarray, vel_ned: np.ndarray, quat_ned_body_wxyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map MAVLink NED (z down) to pybullet-style racing frame (z up, x/y horizontal).
    Assumes quaternion rotates body -> NED; returns quaternion for body -> racing (ENU z-up).
    """
    D = np.diag([1.0, 1.0, -1.0]).astype(np.float64)
    p = D @ np.asarray(pos_ned, dtype=np.float64).reshape(3)
    v = D @ np.asarray(vel_ned, dtype=np.float64).reshape(3)
    q = quat_normalize_wxyz(quat_ned_body_wxyz)
    R_nb = quat_wxyz_to_rotmat(q)
    R_eb = D @ R_nb
    q_out = quat_normalize_wxyz(rotmat_to_quat_wxyz(R_eb))
    return p, v, q_out


def rotvec_to_quat_wxyz(axis_angle: np.ndarray) -> np.ndarray:
    """Small rotation vector (exponential map) to quaternion wxyz."""
    v = np.asarray(axis_angle, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = v / theta
    half = 0.5 * theta
    s = np.sin(half)
    return np.array([np.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)
