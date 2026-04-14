"""
Procedural gate track generation for FlyThruGateProcedural.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

G = 9.81
MAX_A_FEAS = 5.0 * G
V_REF = 5.0


def _truncnorm(
    rng: np.random.Generator, mu: float, sigma: float, low: float, high: float
) -> float:
    for _ in range(256):
        x = rng.normal(mu, sigma)
        if low <= x <= high:
            return float(x)
    return float(np.clip(rng.normal(mu, sigma), low, high))


@dataclass
class TrackConfig:
    num_gates_min: int = 3
    num_gates_max: int = 12
    inter_gate_min: float = 3.0
    inter_gate_max: float = 8.0
    horiz_mu_deg: float = 45.0
    horiz_sigma_deg: float = 40.0
    horiz_low_deg: float = 0.0
    horiz_high_deg: float = 180.0
    elev_mu: float = 0.0
    elev_sigma: float = 1.5
    elev_abs_max: float = 3.0
    yaw_jitter_deg: float = 15.0
    pitch_jitter_deg: float = 10.0
    gate_w: float = 2.0
    gate_h: float = 1.0
    gate_offset_z: float = 0.1


def _segment_acceleration_proxy(dist: float, horiz_turn_deg: float, dz: float) -> float:
    if dist < 0.25:
        dist = 0.25
    theta = np.deg2rad(abs(horiz_turn_deg))
    a_turn = (2.0 * V_REF**2 * np.sin(theta / 2.0)) / dist
    a_z = abs(dz) * (2.0 * G) / max(dist, 0.5)
    return float(np.sqrt(a_turn**2 + a_z**2))


def validate_track(
    centers: np.ndarray,
    segment_horiz_turns_deg: np.ndarray,
    segment_dz: np.ndarray,
) -> bool:
    n = centers.shape[0]
    if len(segment_horiz_turns_deg) != n - 1 or len(segment_dz) != n - 1:
        return False
    for i in range(n - 1):
        d = float(np.linalg.norm(centers[i + 1] - centers[i]))
        a = _segment_acceleration_proxy(d, segment_horiz_turns_deg[i], segment_dz[i])
        if a > MAX_A_FEAS * 1.02:
            return False
    return True


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Quaternion xyzw for PyBullet."""
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([x, y, z, w])


def _mat3_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def generate_track(
    rng: np.random.Generator,
    difficulty: float,
    cfg: TrackConfig | None = None,
    num_gates: int | None = None,
) -> dict[str, Any]:
    cfg = cfg or TrackConfig()
    d = float(np.clip(difficulty, 0.0, 1.0))

    if num_gates is None:
        lo, hi = cfg.num_gates_min, cfg.num_gates_max
        eff_hi = int(lo + round((hi - lo) * (0.25 + 0.75 * d)))
        num_gates = int(rng.integers(lo, eff_hi + 1))

    ig_lo = cfg.inter_gate_min
    ig_hi = cfg.inter_gate_min + d * (cfg.inter_gate_max - cfg.inter_gate_min)
    sig_h = (1.0 - d) * 1e-3 + d * cfg.horiz_sigma_deg
    sig_e = (1.0 - d) * 1e-3 + d * cfg.elev_sigma
    yaw_lim = d * cfg.yaw_jitter_deg
    pitch_lim = d * cfg.pitch_jitter_deg

    max_attempts = 512
    for _ in range(max_attempts):
        centers = np.zeros((num_gates, 3), dtype=np.float64)
        heading = 0.0  # +y is (sin(0), cos(0)) = (0,1)
        z0 = cfg.gate_h / 2.0 + cfg.gate_offset_z
        pos = np.array([0.0, float(rng.uniform(ig_lo, ig_hi)), z0])
        centers[0] = pos.copy()

        for g in range(1, num_gates):
            dist = float(rng.uniform(ig_lo, ig_hi))
            turn_deg = _truncnorm(
                rng,
                cfg.horiz_mu_deg * d,
                sig_h,
                cfg.horiz_low_deg,
                cfg.horiz_high_deg,
            )
            if d < 1e-6:
                turn_deg = 0.0
            heading += np.deg2rad(turn_deg)
            dz = float(
                np.clip(
                    _truncnorm(
                        rng,
                        cfg.elev_mu,
                        sig_e,
                        -cfg.elev_abs_max,
                        cfg.elev_abs_max,
                    ),
                    -cfg.elev_abs_max,
                    cfg.elev_abs_max,
                )
            )
            if d < 1e-6:
                dz = 0.0
            step = np.array([np.sin(heading), np.cos(heading), 0.0]) * dist
            step[2] = dz
            pos = pos + step
            centers[g] = pos

        st_deg: list[float] = []
        sdz: list[float] = []
        for g in range(num_gates - 1):
            v = centers[g + 1] - centers[g]
            sdz.append(float(v[2]))
            if g == 0:
                a0 = 0.0
                a1 = np.arctan2(v[0], v[1])
                dh = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
                st_deg.append(float(abs(np.rad2deg(dh))))
            else:
                u = centers[g] - centers[g - 1]
                a0 = np.arctan2(u[0], u[1])
                a1 = np.arctan2(v[0], v[1])
                dh = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
                st_deg.append(float(abs(np.rad2deg(dh))))

        if not validate_track(centers, np.array(st_deg), np.array(sdz)):
            continue

        quats: list[np.ndarray] = []
        gate_ypr: list[list[float]] = []
        racing_setup: dict[int, list] = {}
        w, h, off = cfg.gate_w, cfg.gate_h, cfg.gate_offset_z

        for g in range(num_gates):
            if g < num_gates - 1:
                v = centers[g + 1] - centers[g]
            else:
                v = centers[g] - centers[g - 1]
            path_yaw = float(np.arctan2(v[0], v[1]))
            yj = (
                rng.uniform(-np.deg2rad(yaw_lim), np.deg2rad(yaw_lim))
                if yaw_lim > 0
                else 0.0
            )
            pj = (
                rng.uniform(-np.deg2rad(pitch_lim), np.deg2rad(pitch_lim))
                if pitch_lim > 0
                else 0.0
            )
            yaw = path_yaw + yj
            pitch = pj
            roll = 0.0
            qu = _quat_from_rpy(roll, pitch, yaw + np.pi / 2.0)
            quats.append(qu)
            gate_ypr.append([yaw, pitch])

            c = centers[g]
            corners_l = np.array(
                [
                    [-w / 2, 0.0, off],
                    [w / 2, 0.0, off],
                    [-w / 2, 0.0, off + h],
                    [w / 2, 0.0, off + h],
                ]
            )
            rot = _mat3_from_rpy(roll, pitch, yaw + np.pi / 2.0)
            corners_w = (rot @ corners_l.T).T + c
            racing_setup[g] = [
                c.tolist(),
                corners_w[0].tolist(),
                corners_w[1].tolist(),
                corners_w[2].tolist(),
                corners_w[3].tolist(),
            ]

        return {
            "centers": centers,
            "quaternions": np.array(quats, dtype=np.float64),
            "racing_setup": racing_setup,
            "num_gates": num_gates,
            "segment_horiz_turns_deg": np.array(st_deg),
            "segment_dz": np.array(sdz),
            "gate_ypr": np.array(gate_ypr),
            "difficulty": d,
        }

    raise RuntimeError("Failed to generate valid track after many attempts")


def make_straight_track(
    num_gates: int = 3,
    spacing: float = 5.0,
    cfg: TrackConfig | None = None,
) -> dict[str, Any]:
    """Collinear gates along +y for MPPI / curriculum sanity checks."""
    cfg = cfg or TrackConfig()
    w, h, off = cfg.gate_w, cfg.gate_h, cfg.gate_offset_z
    z0 = h / 2.0 + off
    centers = np.zeros((num_gates, 3), dtype=np.float64)
    for i in range(num_gates):
        centers[i] = np.array([0.0, float(i * spacing), z0], dtype=np.float64)

    quats: list[np.ndarray] = []
    gate_ypr: list[list[float]] = []
    racing_setup: dict[int, list] = {}
    st_deg: list[float] = []
    sdz: list[float] = []

    for g in range(num_gates):
        if g < num_gates - 1:
            v = centers[g + 1] - centers[g]
        else:
            v = centers[g] - centers[g - 1]
        path_yaw = float(np.arctan2(v[0], v[1]))
        yaw = path_yaw
        pitch = 0.0
        roll = 0.0
        qu = _quat_from_rpy(roll, pitch, yaw + np.pi / 2.0)
        quats.append(qu)
        gate_ypr.append([yaw, pitch])

        c = centers[g]
        corners_l = np.array(
            [
                [-w / 2, 0.0, off],
                [w / 2, 0.0, off],
                [-w / 2, 0.0, off + h],
                [w / 2, 0.0, off + h],
            ]
        )
        rot = _mat3_from_rpy(roll, pitch, yaw + np.pi / 2.0)
        corners_w = (rot @ corners_l.T).T + c
        racing_setup[g] = [
            c.tolist(),
            corners_w[0].tolist(),
            corners_w[1].tolist(),
            corners_w[2].tolist(),
            corners_w[3].tolist(),
        ]
        if g < num_gates - 1:
            vseg = centers[g + 1] - centers[g]
            st_deg.append(0.0)
            sdz.append(float(vseg[2]))

    return {
        "centers": centers,
        "quaternions": np.array(quats, dtype=np.float64),
        "racing_setup": racing_setup,
        "num_gates": num_gates,
        "segment_horiz_turns_deg": np.array(st_deg, dtype=np.float64),
        "segment_dz": np.array(sdz, dtype=np.float64),
        "gate_ypr": np.array(gate_ypr, dtype=np.float64),
        "difficulty": 0.0,
    }


def render_track_matplotlib(track: dict[str, Any], save_path: str | None = None) -> None:
    import matplotlib.pyplot as plt

    c = track["centers"]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(c[:, 0], c[:, 1], "b-", alpha=0.5)
    ax.scatter(c[:, 0], c[:, 1], c="red", s=40, zorder=5)
    for i, p in enumerate(c):
        ax.annotate(str(i), (p[0], p[1]))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Procedural track (top-down)")
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
