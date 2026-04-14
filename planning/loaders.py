from __future__ import annotations

from pathlib import Path

import torch

from aigp.gru_dynamics import GRUDynamics
from ppo import ActorCritic, ActorCriticSB3Compat


def load_gru_dynamics(
    ckpt_path: str | Path,
    device: torch.device | str,
    head_dim: int = 64,
) -> GRUDynamics:
    path = Path(ckpt_path)
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        sd = ckpt["model"]
        meta = ckpt
    else:
        sd = ckpt
        meta = {}
    state_dim = int(meta.get("state_dim", 36))
    action_dim = int(meta.get("action_dim", 4))
    hidden_size = int(meta.get("hidden_size", 128))
    model = GRUDynamics(state_dim, action_dim, hidden_size, head_dim).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


def load_actor_critic(
    ckpt_path: str | Path,
    state_dim: int,
    action_dim: int,
    action_std_init: float,
    device: torch.device | str,
):
    """Load policy weights from a custom .pth or Stable-Baselines3 .zip checkpoint."""
    path = Path(ckpt_path)
    if path.suffix.lower() == ".zip":
        from aigp.sb3_compat import build_actor_critic_sb3_compat_from_sb3_model
        from stable_baselines3 import PPO

        model = PPO.load(str(path), device=device)
        m = build_actor_critic_sb3_compat_from_sb3_model(model, action_std_fallback=action_std_init)
        m = m.to(device)
        m.eval()
        return m

    raw = torch.load(path, map_location=device)
    if isinstance(raw, dict) and "state_dict" in raw:
        meta = str(raw.get("policy_arch", "sb3_compat"))
        sd = raw["state_dict"]
    else:
        sd = raw
        meta = "legacy"

    if meta == "sb3_compat":
        m = ActorCriticSB3Compat(state_dim, action_dim, action_std_init).to(device)
    else:
        m = ActorCritic(state_dim, action_dim, action_std_init).to(device)
    m.load_state_dict(sd)
    m.eval()
    return m
