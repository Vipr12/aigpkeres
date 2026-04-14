"""Residual GRU dynamics model."""
from __future__ import annotations

import torch
import torch.nn as nn


class GRUDynamics(nn.Module):
    """Predicts residual Δs; next_state = s + Δ."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_size: int = 128,
        head_dim: int = 64,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        in_dim = state_dim + action_dim
        self.gru = nn.GRUCell(in_dim, hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_dim),
            nn.ReLU(),
            nn.Linear(head_dim, state_dim),
        )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([state, action], dim=-1)
        if hidden is None:
            h = torch.zeros(
                state.shape[0],
                self.hidden_size,
                device=state.device,
                dtype=state.dtype,
            )
        else:
            h = hidden
        h = self.gru(x, h)
        delta = self.head(h)
        return delta, h

    def predict(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta, h = self.forward(state, action, hidden)
        return state + delta, h

    def rollout(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        state: [B, D], actions: [B, T, A]
        Returns trajectory [B, T+1, D] including initial state.
        """
        B, T, _ = actions.shape
        traj = [state]
        s = state
        h = hidden
        for t in range(T):
            s, h = self.predict(s, actions[:, t], h)
            traj.append(s)
        return torch.stack(traj, dim=1), h
