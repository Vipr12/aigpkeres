"""Data classes for gate detections (2D + 3D)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GateDetection:
    corners: np.ndarray  # [4, 2] pixels TL, TR, BR, BL
    confidence: float
    center_px: tuple[float, float]
    bbox: tuple[float, float, float, float]  # x1,y1,x2,y2
    class_id: int = 0
    visibility: np.ndarray | None = None  # [4] 0/1 per corner

    def __post_init__(self) -> None:
        self.corners = np.asarray(self.corners, dtype=np.float32).reshape(4, 2)


@dataclass(kw_only=True)
class GateDetection3D(GateDetection):
    position_cam: np.ndarray  # [3]
    position_body: np.ndarray  # [3]
    distance: float
    gate_normal: np.ndarray  # [3] unit in camera or body frame (document in detector)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.position_cam = np.asarray(self.position_cam, dtype=np.float64).reshape(3)
        self.position_body = np.asarray(self.position_body, dtype=np.float64).reshape(3)
        self.gate_normal = np.asarray(self.gate_normal, dtype=np.float64).reshape(3)
