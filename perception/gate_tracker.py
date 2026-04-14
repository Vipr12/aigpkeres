"""
Gate map + lightweight odometry drift correction from repeated gate observations.

Works in the same world frame as ``DroneState.position`` (racing z-up after NED
conversion in ``MAVLinkBackend``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from interface.drone_state import DroneState
from interface.mavsdk_types import quat_wxyz_to_rotmat
from perception.gate_detection import GateDetection3D


@dataclass
class _TrackedGate:
    center: np.ndarray
    normal: np.ndarray
    corners: np.ndarray  # [4,3]
    visits: int = 0


class GateTracker:
    def __init__(
        self,
        max_gates: int = 20,
        association_threshold: float = 2.0,
        drift_correction_gain: float = 0.3,
        gate_width_m: float = 1.0,
        gate_height_m: float = 1.0,
    ):
        self.max_gates = int(max_gates)
        self.assoc_thr = float(association_threshold)
        self.gain = float(drift_correction_gain)
        self.gate_w = float(gate_width_m)
        self.gate_h = float(gate_height_m)
        self.drift_offset = np.zeros(3, dtype=np.float64)
        self._gates: list[_TrackedGate] = []
        self.next_gate_idx: int = 0
        self._last_side: float | None = None
        self._stats: dict[str, float] = {}

    def reset(self) -> None:
        self.drift_offset[:] = 0.0
        self._gates.clear()
        self.next_gate_idx = 0
        self._last_side = None
        self._stats = {}

    def _corners_from_center_normal(self, center: np.ndarray, normal: np.ndarray) -> np.ndarray:
        n = normal / (np.linalg.norm(normal) + 1e-9)
        tmp = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(np.dot(n, tmp)) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = np.cross(n, tmp)
        u /= np.linalg.norm(u) + 1e-9
        v = np.cross(n, u)
        v /= np.linalg.norm(v) + 1e-9
        hw, hh = self.gate_w * 0.5, self.gate_h * 0.5
        pts = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pts.append(center + sx * hw * u + sy * hh * v)
        return np.stack(pts, axis=0)

    def _est_gate_center_world(
        self, drone: DroneState, det: GateDetection3D
    ) -> tuple[np.ndarray, np.ndarray]:
        R = quat_wxyz_to_rotmat(drone.orientation)
        p_body = det.position_body.reshape(3)
        center_w = drone.position.reshape(3) + R @ p_body
        normal_w = R @ det.gate_normal.reshape(3)
        normal_w /= np.linalg.norm(normal_w) + 1e-9
        return center_w.astype(np.float64), normal_w.astype(np.float64)

    def update(
        self,
        drone: DroneState,
        detections: list[GateDetection3D],
    ) -> tuple[DroneState, dict[str, Any]]:
        """
        Apply drift correction to drone position copy; update map from detections.
        """
        meta: dict[str, Any] = {"n_detections": len(detections), "n_gates_map": len(self._gates)}
        corrected_pos = drone.position.reshape(3) - self.drift_offset

        for det in detections:
            if det.distance < 0.3 or det.distance > 15.0:
                continue
            gw, nw = self._est_gate_center_world(drone, det)
            if len(self._gates) == 0:
                corners = self._corners_from_center_normal(gw, nw)
                self._gates.append(_TrackedGate(gw.copy(), nw.copy(), corners, visits=1))
                continue
            dists = [float(np.linalg.norm(g.center - gw)) for g in self._gates]
            j = int(np.argmin(dists)) if dists else -1
            if j >= 0 and dists[j] < self.assoc_thr:
                innov = gw - self._gates[j].center
                self.drift_offset += self.gain * innov
                corrected_pos = drone.position.reshape(3) - self.drift_offset
                self._gates[j].center = 0.8 * self._gates[j].center + 0.2 * gw
                self._gates[j].visits += 1
            elif dists and min(dists) > 3.0:
                if len(self._gates) < self.max_gates:
                    corners = self._corners_from_center_normal(gw, nw)
                    self._gates.append(_TrackedGate(gw.copy(), nw.copy(), corners, visits=1))

        self._try_passage(corrected_pos)
        new_drone = DroneState(
            position=corrected_pos,
            velocity=drone.velocity,
            orientation=drone.orientation,
            angular_velocity=drone.angular_velocity,
            acceleration=drone.acceleration,
            timestamp_ms=drone.timestamp_ms,
            position_valid=drone.position_valid,
            attitude_valid=drone.attitude_valid,
            imu_valid=drone.imu_valid,
        )
        meta["next_gate_idx"] = self.next_gate_idx
        meta["drift_offset_norm"] = float(np.linalg.norm(self.drift_offset))
        return new_drone, meta

    def _try_passage(self, pos: np.ndarray) -> None:
        if self.next_gate_idx >= len(self._gates):
            return
        g = self._gates[self.next_gate_idx]
        n = g.normal / (np.linalg.norm(g.normal) + 1e-9)
        side = float(np.dot(pos - g.center, n))
        if self._last_side is None:
            self._last_side = side
            return
        crossed = self._last_side * side < 0
        self._last_side = side
        if not crossed:
            return
        # In-plane offset from gate center (slab along normal for thickness)
        d_plane = float(np.dot(pos - g.center, n))
        if abs(d_plane) > 0.45:
            return
        off = pos - g.center - d_plane * n
        if np.linalg.norm(off) < 0.75 * max(self.gate_w, self.gate_h):
            self.next_gate_idx += 1

    def get_next_gates(self, n: int = 3) -> list[np.ndarray]:
        """Return up to ``n`` gate centers in sequence order (world)."""
        out: list[np.ndarray] = []
        for i in range(self.next_gate_idx, min(self.next_gate_idx + n, len(self._gates))):
            out.append(self._gates[i].center.copy())
        while len(out) < n and out:
            out.append(out[-1].copy())
        return out

    def get_next_gate_corners(self, n_gates: int = 2) -> list[np.ndarray]:
        """Each element [4,3] corners world for lookahead gates (same order as kin obs)."""
        out: list[np.ndarray] = []
        for i in range(self.next_gate_idx, self.next_gate_idx + n_gates):
            if i < len(self._gates):
                out.append(self._gates[i].corners.copy())
            elif self._gates:
                out.append(self._gates[-1].corners.copy())
            else:
                out.append(np.zeros((4, 3), dtype=np.float64))
        return out[:n_gates]

    def get_gate_passage_count(self) -> int:
        return int(self.next_gate_idx)

    def to_gate_positions_torch(
        self, device: str | torch.device, dtype: torch.dtype = torch.float32
    ) -> dict[str, torch.Tensor]:
        """Format expected by ``RacingCost`` / ``MPPIPlanner``."""
        if not self._gates:
            z = torch.zeros((0, 3), device=device, dtype=dtype)
            zc = torch.zeros((0, 4, 3), device=device, dtype=dtype)
            return {"centers": z, "corners": zc}
        centers = torch.stack(
            [torch.as_tensor(g.center, device=device, dtype=dtype) for g in self._gates],
            dim=0,
        )
        corners = torch.stack(
            [torch.as_tensor(g.corners, device=device, dtype=dtype) for g in self._gates],
            dim=0,
        )
        return {"centers": centers, "corners": corners}
