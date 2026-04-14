"""
Track failure tagging and adversarial variation (rejection sampling).
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from gym_pybullet_drones.utils.procedural_track import TrackConfig, generate_track


def tag_failure_causes(track: dict[str, Any]) -> list[str]:
    """
    Heuristic tags for why a track might be hard.
    Categories: tight_turn, elevation, long_segment, chicane, endurance.
    """
    tags: list[str] = []
    st = np.asarray(track.get("segment_horiz_turns_deg", []), dtype=np.float64)
    sdz = np.asarray(track.get("segment_dz", []), dtype=np.float64)
    centers = np.asarray(track["centers"], dtype=np.float64)
    n = int(track.get("num_gates", 0))

    if n > 8:
        tags.append("endurance")
    if len(st) > 0 and np.max(st) > 120.0:
        tags.append("tight_turn")
    if len(sdz) > 0 and np.max(np.abs(sdz)) > 2.0:
        tags.append("elevation")
    if centers.shape[0] >= 2:
        d = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        if np.max(d) > 6.0:
            tags.append("long_segment")
    if len(st) >= 2:
        big = np.sum(st[:-1] > 90.0) + np.sum(st[1:] > 90.0)
        if big >= 2:
            tags.append("chicane")
    if not tags:
        tags.append("unknown")
    return tags


def amplify_track_failure(
    base_track: dict[str, Any],
    tags: list[str],
    rng: np.random.Generator,
    difficulty: float,
    num_variations: int = 10,
) -> list[dict[str, Any]]:
    """
    Generate `num_variations` tracks by tightening TrackConfig along `tags`,
    keeping the same RNG difficulty; uses rejection sampling from generate_track.
    """
    out: list[dict[str, Any]] = []
    for _ in range(num_variations * 8):
        if len(out) >= num_variations:
            break
        cfg = TrackConfig()
        if "tight_turn" in tags:
            cfg.horiz_high_deg = min(180.0, cfg.horiz_high_deg + 15.0)
            cfg.horiz_mu_deg = min(90.0, cfg.horiz_mu_deg + 10.0)
        if "elevation" in tags:
            cfg.elev_abs_max = min(4.0, cfg.elev_abs_max + 0.5)
            cfg.elev_sigma = min(3.0, cfg.elev_sigma + 0.3)
        if "long_segment" in tags:
            cfg.inter_gate_max = min(12.0, cfg.inter_gate_max + 1.0)
        if "endurance" in tags:
            cfg.num_gates_min = min(10, cfg.num_gates_min + 1)
            cfg.num_gates_max = min(14, cfg.num_gates_max + 1)
        try:
            tr = generate_track(rng, difficulty, cfg, None)
        except RuntimeError:
            continue
        if _track_matches_tags(tr, tags):
            out.append(tr)
    while len(out) < num_variations:
        out.append(deepcopy(base_track))
    return out[:num_variations]


def _track_matches_tags(track: dict[str, Any], tags: list[str]) -> bool:
    if not tags or tags == ["unknown"]:
        return True
    new_tags = set(tag_failure_causes(track))
    return any(t in new_tags for t in tags)
