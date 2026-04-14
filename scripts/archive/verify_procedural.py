"""Verify procedural tracks: 100 resets, validation, optional matplotlib."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from gym_pybullet_drones.utils.procedural_track import TrackConfig, generate_track, validate_track


def main() -> None:
    rng = np.random.default_rng(42)
    cfg = TrackConfig()
    for difficulty in [0.0, 0.5, 1.0]:
        for _ in range(100):
            t = generate_track(rng, difficulty, cfg)
            c = t["centers"]
            assert validate_track(c, t["segment_horiz_turns_deg"], t["segment_dz"])
            assert t["num_gates"] >= cfg.num_gates_min
        print(f"difficulty {difficulty}: 100 tracks OK")
    t0 = generate_track(np.random.default_rng(0), 0.6, cfg)
    assert t0["centers"].shape[0] == t0["num_gates"]
    print("verify_procedural: all checks passed.")


if __name__ == "__main__":
    main()
