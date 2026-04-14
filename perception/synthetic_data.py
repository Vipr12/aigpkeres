"""
Synthetic gate images + YOLO keypoint labels for detector pre-training.

Supports:
- ``cv2`` backend: fast procedural perspective gates (default, no PyBullet scene).
- Optional Albumentations post-augmentations when installed.

Writes Ultralytics-compatible layout:
  dataset/images/{train,val}/...
  dataset/labels/{train,val}/...
  dataset/data.yaml
  perception/camera_params.json (written next to dataset or configurable path)
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

try:
    import albumentations as A

    _ALB_AVAILABLE = True
except ImportError:
    A = None  # type: ignore[assignment]
    _ALB_AVAILABLE = False


def make_default_intrinsics(
    image_width: int = 640, image_height: int = 480, fov_deg: float = 60.0
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Pinhole intrinsics similar to PyBullet FOV setup."""
    fx = (image_width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    fy = fx
    cx = image_width / 2.0
    cy = image_height / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    cam_json = {
        "image_width": image_width,
        "image_height": image_height,
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "dist_coeffs": [float(x) for x in dist.tolist()],
    }
    return K, dist, cam_json


def _rot_rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _gate_corners_object_plane(width: float, height: float) -> np.ndarray:
    """4x3 in gate frame (OpenCV camera style): X right, Y down, Z forward through gate."""
    hw, hh = width * 0.5, height * 0.5
    return np.array(
        [
            [-hw, -hh, 0.0],
            [hw, -hh, 0.0],
            [hw, hh, 0.0],
            [-hw, hh, 0.0],
        ],
        dtype=np.float64,
    )


def _sample_distance(rng: random.Random) -> float:
    u = rng.random()
    if u < 0.6:
        return 2.0 + rng.random() * 3.0
    return 1.0 + rng.random() * 7.0


def _build_augmentation_pipeline() -> Any:
    if not _ALB_AVAILABLE or A is None:
        return None
    return A.Compose(
        [
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.9),
            A.GaussNoise(var_limit=(0.01 * 255, 0.03 * 255), p=0.5),
            A.MotionBlur(blur_limit=(3, 15), p=0.4),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=0.5),
        ]
    )


def _yolo_pose_line(
    class_id: int,
    corners_px: np.ndarray,
    img_w: int,
    img_h: int,
    vis: np.ndarray,
) -> str:
    """One YOLO pose line: class cx cy w h x1 y1 v1 ..."""
    x1, y1 = corners_px.min(axis=0)
    x2, y2 = corners_px.max(axis=0)
    bw, bh = max(x2 - x1, 1e-3), max(y2 - y1, 1e-3)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    parts = [
        str(class_id),
        f"{cx / img_w:.6f}",
        f"{cy / img_h:.6f}",
        f"{bw / img_w:.6f}",
        f"{bh / img_h:.6f}",
    ]
    for i in range(4):
        xi, yi = float(corners_px[i, 0]), float(corners_px[i, 1])
        vi = int(vis[i]) if i < len(vis) else 1
        parts.append(f"{xi / img_w:.6f}")
        parts.append(f"{yi / img_h:.6f}")
        parts.append(str(vi))
    return " ".join(parts)


class SyntheticGateDataGenerator:
    """
    Generate synthetic RGB images with gate corner annotations.
    """

    def __init__(
        self,
        image_width: int = 640,
        image_height: int = 480,
        gate_width_m: float = 1.0,
        gate_height_m: float = 1.0,
        backend: Literal["cv2"] = "cv2",
        seed: int = 0,
    ):
        self.w = image_width
        self.h = image_height
        self.gw = gate_width_m
        self.gh = gate_height_m
        self.backend = backend
        self._rng = random.Random(seed)
        self.K, self.dist, self.cam_json = make_default_intrinsics(image_width, image_height)
        self._aug = _build_augmentation_pipeline()

    def save_camera_params(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.cam_json, indent=2), encoding="utf-8")

    def _project_cam(self, corners_cam: np.ndarray) -> np.ndarray:
        """Camera-frame points (Z>0) -> pixels Nx2."""
        pts = []
        for i in range(corners_cam.shape[0]):
            xc = corners_cam[i]
            if xc[2] <= 0.05:
                return np.full((corners_cam.shape[0], 2), np.nan, dtype=np.float64)
            uv = self.K @ xc
            uv = uv[:2] / uv[2]
            pts.append(uv)
        return np.vstack(pts)

    def render_one(self) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """
        Returns (rgb_uint8, list of 4x2 corner pixels per gate, list of visibility 4-vectors).
        May return empty gate list for ``empty`` frames.
        """
        rng = self._rng
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[:] = (rng.randint(40, 90), rng.randint(60, 120), rng.randint(100, 180))

        if rng.random() < 0.1:
            if self._aug is not None:
                img = self._aug(image=img)["image"]
            return img, [], []

        n_gates = rng.randint(1, 3)
        corners_list: list[np.ndarray] = []
        vis_list: list[np.ndarray] = []

        roll_c = math.radians(rng.uniform(-20.0, 20.0))
        pitch_c = math.radians(rng.uniform(-20.0, 20.0))
        yaw_c = math.radians(rng.uniform(-60.0, 60.0))
        R_w_to_c = _rot_rz(yaw_c) @ _rot_ry(pitch_c) @ _rot_rx(roll_c)

        for g in range(n_gates):
            d = _sample_distance(rng)
            lateral = rng.uniform(-0.8, 0.8) * (g + 1)
            vertical = rng.uniform(-0.35, 0.35)
            center_w = np.array([lateral, vertical, d], dtype=np.float64)
            yaw_g = rng.uniform(-0.9, 0.9)
            pitch_g = rng.uniform(-0.4, 0.4)
            roll_g = rng.uniform(-0.35, 0.35)
            R_gate = _rot_rz(yaw_g) @ _rot_ry(pitch_g) @ _rot_rx(roll_g)
            obj = _gate_corners_object_plane(self.gw, self.gh)
            corners_w = (R_gate @ obj.T).T + center_w.reshape(1, 3)
            corners_c = (R_w_to_c @ corners_w.T).T
            px = self._project_cam(corners_c)
            if np.any(np.isnan(px)):
                continue
            vis = np.ones(4, dtype=np.int32)
            if abs(yaw_g) > 0.75:
                vis[0] = vis[3] = 0
            corners_list.append(px.astype(np.float64))
            vis_list.append(vis.astype(np.int32))

        for px in corners_list:
            for i in range(4):
                x, y = int(px[i, 0]), int(px[i, 1])
                cv2.circle(img, (x, y), 4, (0, 255, 255), -1)
            pts = px.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], True, (220, 220, 255), 2)

        if self._aug is not None:
            img = self._aug(image=img)["image"]

        return img, corners_list, vis_list


def write_ultralytics_dataset(
    out_dir: Path,
    n_train: int = 8000,
    n_val: int = 2000,
    seed: int = 42,
    camera_json_path: Path | None = None,
) -> Path:
    """
    Generate train/val split with independent RNG seeds (no leakage).
    Returns path to data.yaml.
    """
    out_dir = Path(out_dir)
    (out_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    gen_tr = SyntheticGateDataGenerator(seed=seed)
    gen_va = SyntheticGateDataGenerator(seed=seed + 10_000_000)
    cam_path = camera_json_path or (Path(__file__).resolve().parents[1] / "perception" / "camera_params.json")
    gen_tr.save_camera_params(cam_path)

    def _write_split(gen: SyntheticGateDataGenerator, n: int, split: str, prefix: str) -> None:
        for i in range(n):
            rgb, corners_list, vis_list = gen.render_one()
            name = f"{prefix}_{i:05d}.png"
            cv2.imwrite(str(out_dir / "images" / split / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            lab_path = out_dir / "labels" / split / f"{prefix}_{i:05d}.txt"
            lines: list[str] = []
            for corners, vis in zip(corners_list, vis_list):
                lines.append(_yolo_pose_line(0, corners, gen.w, gen.h, vis))
            lab_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    _write_split(gen_tr, n_train, "train", "tr")
    _write_split(gen_va, n_val, "val", "va")

    yaml_path = out_dir / "data.yaml"
    yaml_text = f"""path: {out_dir.as_posix()}
train: images/train
val: images/val
nc: 1
names: ['gate']
kpt_shape: [4, 3]
flip_idx: [0, 1, 2, 3]
"""
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Generate synthetic gate YOLO dataset")
    p.add_argument("--out", type=str, default="dataset")
    p.add_argument("--n-train", type=int, default=200)
    p.add_argument("--n-val", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    y = write_ultralytics_dataset(Path(a.out), n_train=a.n_train, n_val=a.n_val, seed=a.seed)
    print("Wrote", y)
