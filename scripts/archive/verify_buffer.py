"""Verify DynamicsReplayBuffer sampling."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from aigp.dynamics_replay_buffer import DynamicsReplayBuffer


def main() -> None:
    buf = DynamicsReplayBuffer(state_dim=36, action_dim=4, capacity=10000)
    for t in range(1000):
        s = np.random.randn(36).astype(np.float32)
        a = np.random.randn(4).astype(np.float32)
        ns = np.random.randn(36).astype(np.float32)
        done = t == 999
        buf.push(s, a, ns, done)
    assert len(buf) == 1000
    S, A, NS, D = buf.sample_sequences(10, 10, rng=np.random.default_rng(0))
    assert S.shape == (10, 10, 36)
    for b in range(10):
        for k in range(9):
            assert not D[b, k]
    p = Path("log_dir/_test_buffer.npz")
    buf.save(p)
    buf2 = DynamicsReplayBuffer.load(p)
    assert len(buf2) == len(buf)
    print("verify_buffer: OK, saved", p)


if __name__ == "__main__":
    main()
