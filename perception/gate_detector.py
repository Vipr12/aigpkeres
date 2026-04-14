"""
YOLOv8-pose gate detector + OpenCV PnP for 3D pose (camera / body frame).
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from perception.gate_detection import GateDetection, GateDetection3D

try:
    from ultralytics import YOLO

    _YOLO_AVAILABLE = True
except ImportError:
    YOLO = None  # type: ignore[misc, assignment]
    _YOLO_AVAILABLE = False


def default_gate_object_points(width_m: float, height_m: float) -> np.ndarray:
    """4x3 object points on gate plane (TL, TR, BR, BL), OpenCV-style axes."""
    hw, hh = width_m * 0.5, height_m * 0.5
    return np.array(
        [
            [-hw, -hh, 0.0],
            [hw, -hh, 0.0],
            [hw, hh, 0.0],
            [-hw, hh, 0.0],
        ],
        dtype=np.float64,
    )


def _rot_body_to_cam() -> np.ndarray:
    """Assume forward camera: body FRD (+F,+R,+D) to OpenCV camera (+X right,+Y down,+Z forward)."""
    return np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)


class GateDetector:
    def __init__(
        self,
        model_path: str | None = None,
        conf_threshold: float = 0.5,
        input_size: tuple[int, int] = (640, 480),
        device: str | None = None,
    ):
        self.conf_threshold = float(conf_threshold)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self._model: Any = None
        if _YOLO_AVAILABLE:
            path = model_path or "yolov8n-pose.pt"
            self._model = YOLO(path)
            if device is not None:
                self._model.to(device)

    def detect(self, image_rgb: np.ndarray) -> list[GateDetection]:
        if self._model is None:
            return []
        img = np.asarray(image_rgb)
        if img.ndim != 3 or img.shape[2] < 3:
            return []
        bgr = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2BGR)
        results = self._model.predict(
            source=bgr,
            conf=self.conf_threshold,
            verbose=False,
            imgsz=max(self.input_size),
        )
        out: list[GateDetection] = []
        for r in results:
            if r.keypoints is None or r.boxes is None:
                continue
            xy = r.keypoints.xy.cpu().numpy()
            cf = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else None
            vis = None
            if r.keypoints.conf is not None:
                vis = (r.keypoints.conf.cpu().numpy() > 0.5).astype(np.float32)
            for i in range(xy.shape[0]):
                kpts = xy[i].reshape(-1, 2)
                if kpts.shape[0] < 4:
                    continue
                corners = kpts[:4].astype(np.float32)
                conf = float(cf[i]) if cf is not None else 1.0
                x1, y1 = corners.min(axis=0)
                x2, y2 = corners.max(axis=0)
                cx, cy = float(corners[:, 0].mean()), float(corners[:, 1].mean())
                v = vis[i, :4] if vis is not None and vis.shape[1] >= 4 else None
                out.append(
                    GateDetection(
                        corners=corners,
                        confidence=conf,
                        center_px=(cx, cy),
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        visibility=v,
                    )
                )
        return out

    def detect_and_estimate_pose(
        self,
        image_rgb: np.ndarray,
        camera_matrix: np.ndarray,
        gate_size_meters: tuple[float, float],
        dist_coeffs: np.ndarray | None = None,
        drone_attitude: np.ndarray | None = None,
    ) -> list[GateDetection3D]:
        """
        PnP per detection. gate_size_meters: (width, height) of opening.
        drone_attitude: optional wxyz quaternion to populate position_body / world hints.
        """
        dcoef = dist_coeffs if dist_coeffs is not None else np.zeros(5, dtype=np.float64)
        K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        obj = default_gate_object_points(float(gate_size_meters[0]), float(gate_size_meters[1]))
        dets = self.detect(image_rgb)
        out3: list[GateDetection3D] = []
        R_bc = _rot_body_to_cam()
        for d in dets:
            img_pts = np.asarray(d.corners, dtype=np.float64).reshape(4, 1, 2)
            ok, rvec, tvec = cv2.solvePnP(
                obj,
                img_pts,
                K,
                dcoef,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if not ok:
                ok, rvec, tvec = cv2.solvePnP(obj, img_pts, K, dcoef, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            R, _ = cv2.Rodrigues(rvec)
            t = tvec.reshape(3)
            # Gate center in camera frame (approx): average of transformed object points
            corners_cam = (R @ obj.T).T + t
            center_cam = corners_cam.mean(axis=0)
            dist = float(np.linalg.norm(center_cam))
            normal_cam = R[:, 2] / (np.linalg.norm(R[:, 2]) + 1e-9)
            pos_body = R_bc.T @ center_cam
            normal_body = R_bc.T @ normal_cam
            if dist < 0.3 or dist > 15.0:
                continue
            if center_cam[2] < 0.1:  # behind camera
                continue
            g3 = GateDetection3D(
                corners=d.corners,
                confidence=d.confidence,
                center_px=d.center_px,
                bbox=d.bbox,
                class_id=d.class_id,
                visibility=d.visibility,
                position_cam=center_cam.astype(np.float64),
                position_body=pos_body.astype(np.float64),
                distance=dist,
                gate_normal=(
                    normal_body / (np.linalg.norm(normal_body) + 1e-9)
                ).astype(np.float64),
            )
            _ = drone_attitude  # reserved for world-frame output extension
            out3.append(g3)
        return out3
