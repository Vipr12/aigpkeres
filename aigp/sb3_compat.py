"""Convert Stable-Baselines3 PPO policies to the custom ActorCritic used by MPPI."""
from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO

from ppo import ActorCriticSB3Compat


def _copy_sb3_policy_to_actor_critic_compat(
    sb3_policy: torch.nn.Module, target: ActorCriticSB3Compat
) -> None:
    sd = sb3_policy.state_dict()
    with torch.no_grad():
        # Pi trunk
        target.actor[0].weight.copy_(sd["mlp_extractor.policy_net.0.weight"])
        target.actor[0].bias.copy_(sd["mlp_extractor.policy_net.0.bias"])
        target.actor[2].weight.copy_(sd["mlp_extractor.policy_net.2.weight"])
        target.actor[2].bias.copy_(sd["mlp_extractor.policy_net.2.bias"])
        target.actor[4].weight.copy_(sd["action_net.weight"])
        target.actor[4].bias.copy_(sd["action_net.bias"])
        # Value trunk
        target.critic[0].weight.copy_(sd["mlp_extractor.value_net.0.weight"])
        target.critic[0].bias.copy_(sd["mlp_extractor.value_net.0.bias"])
        target.critic[2].weight.copy_(sd["mlp_extractor.value_net.2.weight"])
        target.critic[2].bias.copy_(sd["mlp_extractor.value_net.2.bias"])
        target.critic[4].weight.copy_(sd["value_net.weight"])
        target.critic[4].bias.copy_(sd["value_net.bias"])
        # SB3 log_std parameter -> action_var diagonal (variance = exp(2 log_std))
        if "log_std" in sd:
            log_std = sd["log_std"].flatten()
            target.action_var[:] = torch.exp(2.0 * log_std).to(target.action_var.device)


def build_actor_critic_sb3_compat_from_sb3_model(
    model: PPO, action_std_fallback: float = 0.6
) -> ActorCriticSB3Compat:
    if not isinstance(model.observation_space, spaces.Box):
        raise ValueError(
            "MPPI SB3 compat export only supports a flat Box observation_space "
            f"(kin mode). Got {type(model.observation_space).__name__}."
        )
    if len(model.observation_space.shape) != 1:
        raise ValueError(
            "MPPI SB3 compat export expects a 1D Box observation vector. "
            f"Shape was {model.observation_space.shape}."
        )
    obs_dim = int(model.observation_space.shape[0])
    act_dim = int(model.action_space.shape[0])
    ac = ActorCriticSB3Compat(obs_dim, act_dim, action_std_fallback)
    _copy_sb3_policy_to_actor_critic_compat(model.policy, ac)
    if "log_std" not in model.policy.state_dict():
        ac.action_var[:] = action_std_fallback**2
    return ac


def export_actor_critic_torch_for_mppi(
    sb3_zip_or_model: Union[str, Path, PPO],
    out_path: str | Path,
    action_std_fallback: float = 0.6,
    device: str | torch.device = "cpu",
) -> Path:
    """Save an ActorCriticSB3Compat .pth next to SB3 zip for MPPI / legacy loaders."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(sb3_zip_or_model, (str, Path)):
        model = PPO.load(str(sb3_zip_or_model), device=device)
    else:
        model = sb3_zip_or_model
    ac = build_actor_critic_sb3_compat_from_sb3_model(
        model, action_std_fallback=action_std_fallback
    )
    ac = ac.to(torch.device(device))
    torch.save(
        {"state_dict": ac.state_dict(), "policy_arch": "sb3_compat"},
        path,
    )
    return path
