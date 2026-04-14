"""
Model Predictive Path Integral control with batched GRU dynamics rollouts.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from aigp.gru_dynamics import GRUDynamics
from planning.config import MPPI_DEFAULTS
from planning.costs import RacingCost, gate_tensors_from_racing_setup


def rollout_dynamics_batched(
    model: GRUDynamics,
    s0: torch.Tensor,
    actions: torch.Tensor,
    hidden: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    s0: [K, D], actions: [K, H, A], hidden: [K, Hd] or None
    Returns predicted states along horizon [K, H, D] (post-transition states)
    and final hidden [K, Hd].
    """
    K, H, _ = actions.shape
    s = s0
    h = hidden
    if h is None:
        h = torch.zeros(
            K,
            model.hidden_size,
            device=s.device,
            dtype=s.dtype,
        )
    outs = []
    for t in range(H):
        delta, h = model.forward(s, actions[:, t], h)
        s = s + delta
        outs.append(s)
    traj = torch.stack(outs, dim=1)
    return traj, h


class MPPIPlanner:
    def __init__(
        self,
        dynamics_model: GRUDynamics,
        ppo_policy: nn.Module,
        cost_fn: RacingCost,
        K: int | None = None,
        H: int | None = None,
        sigma: float | None = None,
        temperature: float | None = None,
        action_dim: int | None = None,
        action_low: float = -1.0,
        action_high: float = 1.0,
        device: str | torch.device | None = None,
    ):
        d = MPPI_DEFAULTS
        self.dynamics = dynamics_model
        self.policy = ppo_policy
        self.cost_fn = cost_fn
        self.K = int(K if K is not None else d["K"])
        self.H = int(H if H is not None else d["H"])
        self.sigma = float(sigma if sigma is not None else d["sigma"])
        self.temperature = float(
            temperature if temperature is not None else d["temperature"]
        )
        self.action_dim = int(action_dim if action_dim is not None else d["action_dim"])
        self.action_low = float(action_low)
        self.action_high = float(action_high)
        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._prev_mean_actions: torch.Tensor | None = None

    def reset(self) -> None:
        self._prev_mean_actions = None

    def plan(
        self,
        state: torch.Tensor,
        gru_hidden: torch.Tensor | None,
        gate_positions: dict[str, Any],
        next_gate_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """
        state: [1, D] or [D] float tensor on any device (moved to planner device)
        gru_hidden: [1, Hd] or [Hd] or None — seed hidden for **parallel** rollouts
        gate_positions: dict with 'centers', 'corners' tensors (CPU or GPU)

        Returns:
            first_action [action_dim] on planner device,
            new_hidden [1, Hd] after a single ground-truth predict step is NOT done here;
            for API compatibility returns gru_hidden argument unchanged (controller updates h),
            info dict.
        """
        st = state.to(self.device, dtype=torch.float32).view(1, -1)
        if gru_hidden is not None:
            h0 = gru_hidden.to(self.device, dtype=torch.float32).view(1, -1)
            h_batch = h0.expand(self.K, -1).contiguous()
        else:
            h_batch = torch.zeros(
                self.K,
                self.dynamics.hidden_size,
                device=self.device,
                dtype=torch.float32,
            )

        with torch.no_grad():
            a0 = self.policy.mean_action(st).view(self.action_dim)
            if self._prev_mean_actions is None:
                mean_seq = a0.view(1, -1).expand(self.H, -1).clone()
            else:
                mean_seq = torch.roll(self._prev_mean_actions, shifts=-1, dims=0)
                mean_seq[-1] = a0

            noise = torch.randn(
                self.K, self.H, self.action_dim, device=self.device, dtype=torch.float32
            )
            actions = mean_seq.view(1, self.H, self.action_dim) + self.sigma * noise
            actions = torch.clamp(actions, self.action_low, self.action_high)

            s0 = st.expand(self.K, -1)
            pred_states, _ = rollout_dynamics_batched(
                self.dynamics, s0, actions, h_batch
            )

            def value_fn(s_last: torch.Tensor) -> torch.Tensor:
                return self.policy.value(s_last)

            costs = self.cost_fn(
                pred_states,
                actions,
                gate_positions,
                next_gate_idx,
                value_fn=value_fn,
            )

            lam = max(self.temperature, 1e-6)
            weights = torch.softmax(-costs / lam, dim=0)
            w_view = weights.view(self.K, 1, 1)
            optimal_seq = (w_view * actions).sum(dim=0)

        self._prev_mean_actions = optimal_seq.detach().clone()
        first = optimal_seq[0].detach()
        info = {
            "best_cost": float(costs.min().item()),
            "mean_cost": float(costs.mean().item()),
            "worst_cost": float(costs.max().item()),
            "weights_entropy": float(
                (-weights * (weights.clamp(min=1e-9).log())).sum().item()
            ),
            "mean_seq_norm": float(mean_seq.norm().item()),
        }
        h_out = (
            gru_hidden.to(self.device, dtype=torch.float32).view(1, -1)
            if gru_hidden is not None
            else torch.zeros(
                1,
                self.dynamics.hidden_size,
                device=self.device,
                dtype=torch.float32,
            )
        )
        return first, h_out, info
