"""
Trajectory costs for MPPI on 36-D kin observations (FlyThruGateProcedural layout).
"""
from __future__ import annotations

from typing import Any, Callable

import torch

from planning.config import RACING_COST_DEFAULTS


def position_from_obs_and_corners(
    obs: torch.Tensor,
    corners_world: torch.Tensor,
    rel_start_idx: int = 12,
) -> torch.Tensor:
    """
    Recover world xyz from kin obs relative gate block (first lookahead gate).

    obs[..., 36]: layout [vx,vy,vz (3), R flat (9), rel corner0..3 for gate A (12),
                   rel corner0..3 for gate B (12)].
    corners_world: [4, 3] world-frame corners for the **first** encoded gate (next gate).

    Returns [...] positions with same leading batch shape as obs[..., :36].
    """
    rel = obs[..., rel_start_idx : rel_start_idx + 12].reshape(*obs.shape[:-1], 4, 3)
    cw = corners_world.to(device=obs.device, dtype=obs.dtype).view(
        *([1] * (rel.dim() - 2)), 4, 3
    )
    while cw.dim() < rel.dim():
        cw = cw.unsqueeze(0)
    cw = cw.expand_as(rel)
    return (cw - rel).mean(dim=-2)


def _gate_aabb(corners: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """corners [4,3] -> mn, mx each [3]"""
    mn = corners.min(dim=0).values
    mx = corners.max(dim=0).values
    return mn, mx


def _plane_normal_forward(
    centers: torch.Tensor, gate_idx: int, num_gates: int
) -> torch.Tensor:
    """Unit normal pointing roughly through the gate along the track."""
    G = centers.shape[0]
    g = int(gate_idx)
    if g < G - 1:
        v = centers[g + 1] - centers[g]
    else:
        v = centers[g] - centers[g - 1]
    n = torch.linalg.norm(v).clamp(min=1e-6)
    return v / n


class RacingCost:
    def __init__(
        self,
        gate_progress_weight: float | None = None,
        gate_passage_bonus: float | None = None,
        next_gate_weight: float | None = None,
        follow_gate_weight: float | None = None,
        follow_passage_scale: float | None = None,
        velocity_alignment_weight: float | None = None,
        collision_weight: float | None = None,
        smoothness_weight: float | None = None,
        terminal_value_weight: float | None = None,
        collision_margin_m: float | None = None,
    ):
        d = RACING_COST_DEFAULTS
        self.w_prog = float(
            gate_progress_weight if gate_progress_weight is not None else d["gate_progress_weight"]
        )
        self.w_pass = float(
            gate_passage_bonus if gate_passage_bonus is not None else d["gate_passage_bonus"]
        )
        self.w_next = float(
            next_gate_weight if next_gate_weight is not None else d["next_gate_weight"]
        )
        self.w_follow = float(
            follow_gate_weight if follow_gate_weight is not None else d["follow_gate_weight"]
        )
        self.w_follow_pass = float(
            follow_passage_scale
            if follow_passage_scale is not None
            else d["follow_passage_scale"]
        )
        self.w_vel = float(
            velocity_alignment_weight
            if velocity_alignment_weight is not None
            else d["velocity_alignment_weight"]
        )
        self.w_col = float(
            collision_weight if collision_weight is not None else d["collision_weight"]
        )
        self.w_smooth = float(
            smoothness_weight if smoothness_weight is not None else d["smoothness_weight"]
        )
        self.w_term = float(
            terminal_value_weight
            if terminal_value_weight is not None
            else d["terminal_value_weight"]
        )
        self.collision_margin = float(
            collision_margin_m
            if collision_margin_m is not None
            else d["collision_margin_m"]
        )

    def __call__(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        gate_positions: dict[str, Any],
        next_gate_idx: int,
        value_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        states: [K, H, state_dim] predicted trajectory (observations)
        actions: [K, H, action_dim]
        gate_positions: dict with keys 'centers' [G,3], 'corners' [G,4,3] torch tensors
        next_gate_idx: gate index we are aiming for
        value_fn: optional critic V(s) for last state, returns [K]

        Returns: [K] scalar cost per trajectory (lower is better).
        """
        centers = gate_positions["centers"].to(
            device=states.device, dtype=states.dtype
        )
        corners_all = gate_positions["corners"].to(
            device=states.device, dtype=states.dtype
        )
        K, H, _ = states.shape
        ng = int(next_gate_idx)
        G = centers.shape[0]
        ng1 = min(ng + 1, G - 1)
        target_c = centers[ng].view(1, 1, 3).expand(K, H, 3)
        target_c1 = centers[ng1].view(1, 1, 3).expand(K, H, 3)
        corners_next = corners_all[ng]
        corners_follow = corners_all[ng1]

        pos0 = position_from_obs_and_corners(states, corners_next, rel_start_idx=12)
        pos1 = position_from_obs_and_corners(states, corners_follow, rel_start_idx=24)
        w_sum = max(self.w_next + self.w_follow, 1e-6)
        wn = self.w_next / w_sum
        wf = self.w_follow / w_sum
        pos = wn * pos0 + wf * pos1

        dist0 = torch.linalg.norm(pos0 - target_c, dim=-1)
        prev_d0 = torch.cat([dist0[:, :1], dist0[:, :-1]], dim=1)
        progress0 = (prev_d0 - dist0).clamp(min=0.0).sum(dim=1)

        dist1 = torch.linalg.norm(pos1 - target_c1, dim=-1)
        prev_d1 = torch.cat([dist1[:, :1], dist1[:, :-1]], dim=1)
        progress1 = (prev_d1 - dist1).clamp(min=0.0).sum(dim=1)

        progress = self.w_next * progress0 + self.w_follow * progress1

        def _passage_count(pos_est: torch.Tensor, gate_idx: int) -> torch.Tensor:
            n_plane = _plane_normal_forward(centers, gate_idx, G).to(
                states.device, states.dtype
            )
            c0 = centers[gate_idx]
            sgn = torch.sign(torch.sum((pos_est - c0) * n_plane.view(1, 1, 3), dim=-1))
            cross_seg = (sgn[:, 1:] * sgn[:, :-1] < 0).float()
            mn, mx = _gate_aabb(corners_all[gate_idx])
            mid = 0.5 * (pos_est[:, :-1] + pos_est[:, 1:])
            inside_mid = (
                (mid >= mn.view(1, 1, 3) - 1e-3)
                & (mid <= mx.view(1, 1, 3) + 1e-3)
            ).all(dim=-1).float()
            return (cross_seg * inside_mid).sum(dim=1).clamp(max=8.0)

        passage0 = _passage_count(pos0, ng)
        passage1 = _passage_count(pos1, ng1) if ng1 != ng else torch.zeros_like(passage0)
        passage = self.w_next * passage0 + self.w_follow_pass * self.w_follow * passage1

        vel = states[..., :3]
        dir0 = target_c - pos0
        dir0 = dir0 / torch.linalg.norm(dir0, dim=-1, keepdim=True).clamp(min=1e-6)
        dir1 = target_c1 - pos1
        dir1 = dir1 / torch.linalg.norm(dir1, dim=-1, keepdim=True).clamp(min=1e-6)
        to_g_n = self.w_next * dir0 + self.w_follow * dir1
        to_g_n = to_g_n / torch.linalg.norm(to_g_n, dim=-1, keepdim=True).clamp(min=1e-6)
        v_n = torch.linalg.norm(vel, dim=-1, keepdim=True).clamp(min=1e-6)
        cos_al = (vel * to_g_n).sum(dim=-1) / v_n.squeeze(-1).clamp(min=1e-6)
        align = cos_al.clamp(-1.0, 1.0).sum(dim=1)

        col_pen = torch.zeros(K, device=states.device, dtype=states.dtype)
        for g in range(G):
            mn_g, mx_g = _gate_aabb(corners_all[g])
            mn_s = mn_g - self.collision_margin
            mx_s = mx_g + self.collision_margin
            inside_box = (
                (pos0 >= mn_s.view(1, 1, 3))
                & (pos0 <= mx_s.view(1, 1, 3))
            ).all(dim=-1)
            dist_plane = torch.abs(
                torch.sum((pos0 - centers[g]) * _plane_normal_forward(centers, g, G), dim=-1)
            )
            near_plane = dist_plane < 0.25
            col_pen = col_pen + (inside_box & near_plane).float().sum(dim=1)

        d_act = actions[:, 1:] - actions[:, :-1]
        smooth = (d_act**2).sum(dim=(1, 2))

        cost = (
            -self.w_prog * progress
            -self.w_pass * passage
            -self.w_vel * align
            + self.w_col * col_pen
            + self.w_smooth * smooth
        )

        if value_fn is not None:
            V = value_fn(states[:, -1])
            cost = cost - self.w_term * V

        return cost


def gate_tensors_from_racing_setup(
    racing_setup: dict[int, list] | dict[str, list],
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Build centers [G,3] and corners [G,4,3] from env racing_setup dict."""
    keys = sorted(int(k) for k in racing_setup.keys())
    G = len(keys)
    centers = torch.zeros((G, 3), device=device, dtype=dtype)
    corners = torch.zeros((G, 4, 3), device=device, dtype=dtype)
    for i, k in enumerate(keys):
        entry = racing_setup[k]
        centers[i] = torch.tensor(entry[0], device=device, dtype=dtype)
        for j in range(4):
            corners[i, j] = torch.tensor(entry[j + 1], device=device, dtype=dtype)
    return {"centers": centers, "corners": corners}
