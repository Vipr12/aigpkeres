"""
Abstract backend: pybullet Gym env vs MAVLink + tracker (same planner interface).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch

from planning.costs import gate_tensors_from_racing_setup


class EnvBackend(ABC):
    @abstractmethod
    def get_state_vector(self) -> np.ndarray:
        """Current policy state (36,) float32 kinematic layout."""

    @abstractmethod
    def get_camera_frame(self) -> np.ndarray:
        """RGB uint8 [H,W,3] if available."""

    @abstractmethod
    def send_action(self, action: np.ndarray) -> None:
        """Apply one control step (env-specific shape)."""

    @abstractmethod
    def get_gate_positions_torch(self) -> dict[str, torch.Tensor]:
        """Torch dict for ``RacingCost`` (centers [G,3], corners [G,4,3])."""

    @abstractmethod
    def is_done(self) -> bool:
        """Episode terminated (race-specific)."""

    @abstractmethod
    def reset(self, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """Reset backend; return (state_vector, info)."""


class PybulletBackend(EnvBackend):
    """Wraps ``FlyThruGateProcedural`` (or compatible) Gymnasium env."""

    def __init__(self, env: Any, device: torch.device | str = "cpu"):
        self.env = env
        self.device = torch.device(device)
        self._last_obs = np.zeros(36, dtype=np.float32)
        self._last_info: dict = {}
        self._term = False
        self._trunc = False

    def get_state_vector(self) -> np.ndarray:
        return self._last_obs.copy()

    def get_camera_frame(self) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def send_action(self, action: np.ndarray) -> None:
        raise RuntimeError("Use step(); send_action is not used for PybulletBackend.")

    def get_gate_positions_torch(self) -> dict[str, torch.Tensor]:
        return gate_tensors_from_racing_setup(
            self.env.unwrapped.racing_setup,
            device=self.device,
            dtype=torch.float32,
        )

    def is_done(self) -> bool:
        return bool(self._term or self._trunc)

    def reset(self, options: dict | None = None) -> tuple[np.ndarray, dict]:
        obs, info = self.env.reset(options=options or {})
        self._last_obs = self._flat(obs)
        self._last_info = info
        self._term = self._trunc = False
        return self._last_obs.copy(), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        obs, r, term, trunc, info = self.env.step(action.reshape(1, -1))
        self._last_obs = self._flat(obs)
        self._last_info = info
        self._term, self._trunc = bool(term), bool(trunc)
        return self._last_obs.copy(), float(r), self._term, self._trunc, info

    @staticmethod
    def _flat(obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=np.float32).reshape(-1)


class MAVLinkBackend(EnvBackend):
    """
    Synchronous façade: async ``RaceController`` pushes latest kin obs + gates each tick.
    """

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self._state = np.zeros(36, dtype=np.float32)
        self._gates: dict[str, torch.Tensor] | None = None
        self._done = False
        self._info: dict = {}

    def set_state(
        self,
        kin36: np.ndarray,
        gate_dict: dict[str, torch.Tensor] | None,
        info: dict | None = None,
        done: bool = False,
    ) -> None:
        self._state = np.asarray(kin36, dtype=np.float32).reshape(36)
        self._gates = gate_dict
        self._done = bool(done)
        self._info = dict(info or {})

    def get_state_vector(self) -> np.ndarray:
        return self._state.copy()

    def get_camera_frame(self) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def send_action(self, action: np.ndarray) -> None:
        _ = action

    def get_gate_positions_torch(self) -> dict[str, torch.Tensor]:
        if self._gates is not None:
            return self._gates
        z = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
        return {"centers": z, "corners": z}

    def is_done(self) -> bool:
        return self._done

    def reset(self, options: dict | None = None) -> tuple[np.ndarray, dict]:
        self._done = False
        return self._state.copy(), {"next_gate_idx": 0}
