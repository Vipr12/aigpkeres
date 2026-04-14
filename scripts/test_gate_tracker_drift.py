"""Tracker absorbs repeated gate-map vs measurement offset (drift proxy)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interface.drone_state import DroneState
from perception.gate_detection import GateDetection3D
from perception.gate_tracker import GateTracker


def main() -> None:
    tr = GateTracker(drift_correction_gain=0.5, association_threshold=3.0)
    drone0 = DroneState(
        position=np.array([0.0, 0.0, 1.0]),
        velocity=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
        acceleration=np.zeros(3),
        timestamp_ms=0,
    )
    det0 = GateDetection3D(
        corners=np.zeros((4, 2), dtype=np.float32),
        confidence=1.0,
        center_px=(0.0, 0.0),
        bbox=(0.0, 0.0, 1.0, 1.0),
        position_cam=np.zeros(3),
        position_body=np.array([3.0, 0.0, 0.0], dtype=np.float64),
        distance=3.0,
        gate_normal=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    tr.update(drone0, [det0])
    assert len(tr._gates) == 1

    # Odometry jumps +0.1m X but measurement still places gate at same world location
    drone1 = DroneState(
        position=np.array([0.1, 0.0, 1.0]),
        velocity=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
        acceleration=np.zeros(3),
        timestamp_ms=1,
    )
    det1 = GateDetection3D(
        corners=np.zeros((4, 2), dtype=np.float32),
        confidence=1.0,
        center_px=(0.0, 0.0),
        bbox=(0.0, 0.0, 1.0, 1.0),
        position_cam=np.zeros(3),
        position_body=np.array([3.0, 0.0, 0.0], dtype=np.float64),
        distance=3.0,
        gate_normal=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    corr, _ = tr.update(drone1, [det1])
    print(f"drift_offset={tr.drift_offset}, corrected_pos={corr.position}")
    assert np.linalg.norm(tr.drift_offset) > 0.01
    assert np.linalg.norm(corr.position - np.array([0.0, 0.0, 1.0])) < 0.2


if __name__ == "__main__":
    main()
