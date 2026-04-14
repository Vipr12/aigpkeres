"""Circular replay buffer for (s, a, s', done) dynamics learning."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class DynamicsReplayBuffer:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        capacity: int = 1_000_000,
        dtype: np.dtype = np.float32,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.capacity = int(capacity)
        self.dtype = dtype
        self.states = np.zeros((capacity, state_dim), dtype=dtype)
        self.actions = np.zeros((capacity, action_dim), dtype=dtype)
        self.next_states = np.zeros((capacity, state_dim), dtype=dtype)
        self.dones = np.zeros((capacity,), dtype=np.bool_)
        self.size = 0
        self.idx = 0

    def _phys(self, logical_i: int) -> int:
        if self.size < self.capacity:
            return logical_i
        return (self.idx + logical_i) % self.capacity

    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        s = np.asarray(state, dtype=self.dtype).reshape(-1)
        a = np.asarray(action, dtype=self.dtype).reshape(-1)
        ns = np.asarray(next_state, dtype=self.dtype).reshape(-1)
        assert s.shape[0] == self.state_dim
        assert a.shape[0] == self.action_dim
        assert ns.shape[0] == self.state_dim
        self.states[self.idx] = s
        self.actions[self.idx] = a
        self.next_states[self.idx] = ns
        self.dones[self.idx] = bool(done)
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def _linearize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = self.size
        s = np.empty((n, self.state_dim), dtype=self.dtype)
        a = np.empty((n, self.action_dim), dtype=self.dtype)
        ns = np.empty((n, self.state_dim), dtype=self.dtype)
        d = np.empty((n,), dtype=np.bool_)
        for i in range(n):
            p = self._phys(i)
            s[i] = self.states[p]
            a[i] = self.actions[p]
            ns[i] = self.next_states[p]
            d[i] = self.dones[p]
        return s, a, ns, d

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        s, a, ns, d = self._linearize()
        np.savez_compressed(
            path,
            states=s,
            actions=a,
            next_states=ns,
            dones=d,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            capacity=self.capacity,
            idx=self.idx,
            size=self.size,
        )

    @classmethod
    def load(cls, path: str | Path) -> "DynamicsReplayBuffer":
        data = np.load(path, allow_pickle=False)
        state_dim = int(data["state_dim"])
        action_dim = int(data["action_dim"])
        cap = int(data["capacity"])
        buf = cls(state_dim, action_dim, capacity=cap)
        n = int(data["size"])
        s, a, ns, d = data["states"], data["actions"], data["next_states"], data["dones"]
        for i in range(n):
            buf.states[i] = s[i]
            buf.actions[i] = a[i]
            buf.next_states[i] = ns[i]
            buf.dones[i] = d[i]
        buf.size = n
        buf.idx = int(data["idx"]) % buf.capacity
        return buf

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = rng or np.random.default_rng()
        n = self.size
        if n < seq_len:
            raise ValueError("Not enough data for seq_len")
        valid: list[int] = []
        for t in range(n - seq_len + 1):
            ok = True
            for k in range(seq_len - 1):
                if self.dones[self._phys(t + k)]:
                    ok = False
                    break
            if ok:
                valid.append(t)
        if not valid:
            raise ValueError("No valid sequences (check dones)")
        picks = rng.choice(valid, size=batch_size, replace=len(valid) < batch_size)
        S = np.zeros((batch_size, seq_len, self.state_dim), dtype=self.dtype)
        A = np.zeros((batch_size, seq_len, self.action_dim), dtype=self.dtype)
        NS = np.zeros((batch_size, seq_len, self.state_dim), dtype=self.dtype)
        D = np.zeros((batch_size, seq_len), dtype=np.bool_)
        for b, t0 in enumerate(picks):
            for k in range(seq_len):
                p = self._phys(t0 + k)
                S[b, k] = self.states[p]
                A[b, k] = self.actions[p]
                NS[b, k] = self.next_states[p]
                D[b, k] = self.dones[p]
        return S, A, NS, D
