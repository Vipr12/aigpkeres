"""
Fine-tune YOLOv8n-pose on synthetic gate dataset.

  python scripts/train_gate_detector.py --data dataset/data.yaml
  python scripts/train_gate_detector.py --generate-dataset --out-dir dataset

Requires: pip install ultralytics (see requirements-dcl.txt)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="dataset/data.yaml")
    ap.add_argument("--generate-dataset", action="store_true")
    ap.add_argument("--out-dir", type=str, default="dataset")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--name", type=str, default="gate_detector_v1")
    ap.add_argument("--benchmark-fps", action="store_true")
    args = ap.parse_args()

    if args.generate_dataset:
        from perception.synthetic_data import write_ultralytics_dataset

        out = Path(args.out_dir)
        yaml = write_ultralytics_dataset(
            out, n_train=args.n_train, n_val=args.n_val, seed=42
        )
        print(f"Dataset written: {yaml}")
        args.data = str(yaml)

    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit("Install ultralytics: pip install ultralytics") from e

    model = YOLO("yolov8n-pose.pt")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        name=args.name,
    )

    out_weights = Path("runs/pose") / args.name / "weights" / "best.pt"
    if not out_weights.is_file():
        out_weights = Path("runs/pose") / args.name / "weights" / "last.pt"
    if out_weights.is_file():
        m2 = YOLO(str(out_weights))
        m2.export(format="onnx", simplify=True, half=True)
        print(f"Exported ONNX next to {out_weights}")

    if args.benchmark_fps:
        w = YOLO(str(out_weights) if out_weights.is_file() else "yolov8n-pose.pt")
        img = (np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),)
        t0 = time.perf_counter()
        for _ in range(100):
            w.predict(img[0], verbose=False, imgsz=args.imgsz)
        dt = (time.perf_counter() - t0) / 100.0
        print(f"Mean inference time: {dt*1000:.2f} ms (~{1.0/dt:.1f} FPS)")


if __name__ == "__main__":
    main()
