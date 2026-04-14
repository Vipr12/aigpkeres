"""
Train residual GRU dynamics model from DynamicsReplayBuffer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from aigp.dynamics_replay_buffer import DynamicsReplayBuffer
from aigp.gru_dynamics import GRUDynamics

CONFIG = {
    "buffer_path": "log_dir/dynamics_replay.npz",
    "batch_size": 256,
    "seq_len": 10,
    "lr": 1e-3,
    "epochs": 80,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "hidden_size": 128,
    "head_dim": 64,
    "tf_start": 0.5,
    "tf_end": 0.0,
    "val_frac": 0.2,
    "checkpoint_dir": "log_dir/dynamics_ckpt",
}


def _mse_multistep(
    model: GRUDynamics,
    S: torch.Tensor,
    A: torch.Tensor,
    NS: torch.Tensor,
    tf_ratio: float,
) -> torch.Tensor:
    """S, A, NS: [B, T, dim]. Teacher-forcing mix on state input."""
    B, T, D = S.shape
    loss = torch.zeros((), device=S.device)
    s_pred = S[:, 0].clone()
    h = None
    for t in range(T):
        s_true = S[:, t]
        use_tf = torch.rand(1).item() < tf_ratio if model.training else False
        s_in = s_true if use_tf else s_pred.detach()
        delta, h = model.forward(s_in, A[:, t], h)
        s_next_pred = s_in + delta
        target = NS[:, t]
        loss = loss + torch.mean((s_next_pred - target) ** 2)
        s_pred = s_next_pred
    return loss / T


@torch.no_grad()
def rollout_error(
    model: GRUDynamics,
    buf: DynamicsReplayBuffer,
    seq_len: int,
    n_batches: int,
    horizon: int,
    device: str,
    rng: np.random.Generator,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for _ in range(n_batches):
        S, A, NS, _ = buf.sample_sequences(32, seq_len, rng=rng)
        S = torch.tensor(S, device=device, dtype=torch.float32)
        A = torch.tensor(A, device=device, dtype=torch.float32)
        NS = torch.tensor(NS, device=device, dtype=torch.float32)
        B = S.shape[0]
        s = S[:, 0]
        h = None
        for t in range(min(horizon, seq_len)):
            delta, h = model.forward(s, A[:, t], h)
            s = s + delta
            total += torch.mean((s - NS[:, t]) ** 2).item()
            count += 1
    return total / max(count, 1)


def train_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", type=str, default=CONFIG["buffer_path"])
    ap.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    ap.add_argument("--device", type=str, default=CONFIG["device"])
    args = ap.parse_args()

    cfg = dict(CONFIG)
    device = args.device
    buf = DynamicsReplayBuffer.load(args.buffer)
    n = len(buf)
    if n < cfg["seq_len"] + 10:
        raise SystemExit(f"Buffer too small: {n}")

    state_dim = buf.state_dim
    action_dim = buf.action_dim
    model = GRUDynamics(
        state_dim, action_dim, cfg["hidden_size"], cfg["head_dim"]
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    rng = np.random.default_rng(0)
    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    for epoch in range(args.epochs):
        tf_ratio = cfg["tf_start"] + (cfg["tf_end"] - cfg["tf_start"]) * (
            epoch / max(args.epochs - 1, 1)
        )
        model.train()
        S, A, NS, _ = buf.sample_sequences(cfg["batch_size"], cfg["seq_len"], rng=rng)
        S_t = torch.tensor(S, device=device, dtype=torch.float32)
        A_t = torch.tensor(A, device=device, dtype=torch.float32)
        NS_t = torch.tensor(NS, device=device, dtype=torch.float32)
        loss = _mse_multistep(model, S_t, A_t, NS_t, tf_ratio)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            vloss = _mse_multistep(model, S_t, A_t, NS_t, 0.0)
        sched.step(vloss)
        err1 = rollout_error(
            model, buf, cfg["seq_len"], 4, 1, device, rng
        )
        err5 = rollout_error(
            model, buf, cfg["seq_len"], 4, 5, device, rng
        )
        err10 = rollout_error(
            model, buf, cfg["seq_len"], 4, 10, device, rng
        )
        print(
            f"epoch {epoch} train_loss={loss.item():.6f} val_tf0={vloss.item():.6f} "
            f"roll_mse_1={err1:.6f} roll_mse_5={err5:.6f} roll_mse_10={err10:.6f} tf={tf_ratio:.3f}"
        )
        if vloss.item() < best_val:
            best_val = vloss.item()
            ckpt = Path(cfg["checkpoint_dir"]) / "gru_dynamics_best.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "state_dim": state_dim,
                    "action_dim": action_dim,
                    "hidden_size": cfg["hidden_size"],
                },
                ckpt,
            )
            print("  saved", ckpt)


if __name__ == "__main__":
    train_main()
