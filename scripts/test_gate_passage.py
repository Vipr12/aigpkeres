"""Verify gate plane crossing advances ``next_gate_idx``."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from perception.gate_tracker import GateTracker, _TrackedGate


def main() -> None:
    tr = GateTracker()
    center = np.array([5.0, 0.0, 1.0], dtype=np.float64)
    normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    corners = tr._corners_from_center_normal(center, normal)
    tr._gates.append(_TrackedGate(center, normal, corners, visits=1))
    tr.next_gate_idx = 0

    # Gate lies in yz plane at x=5; approach along +x
    for x in [4.7, 4.9, 5.15]:
        pos = np.array([x, 0.0, 1.0], dtype=np.float64)
        tr._try_passage(pos)
    assert tr.next_gate_idx == 1, f"expected passage, got idx {tr.next_gate_idx}"
    print("gate passage ok")


if __name__ == "__main__":
    main()
