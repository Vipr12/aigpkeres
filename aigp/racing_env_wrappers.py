"""Gymnasium wrappers for Stable-Baselines3 training on gate-racing envs."""
from __future__ import annotations

import numpy as np
import gymnasium as gym
import pybullet as p
from gymnasium import spaces


class VisionImuDictWrapper(gym.ObservationWrapper):
    """RGB camera (H,W,3) + simulated 6D IMU (acc body FRD, gyro body rad/s).

    Wraps an env whose base observation is onboard RGB (NUM_DRONES, H, W, 4).
    The policy sees only ``image`` and ``imu`` — no privileged gate geometry.
    """

    def __init__(self, env: gym.Env, *, imu_noise_std: float = 0.0):
        super().__init__(env)
        self._imu_noise_std = float(imu_noise_std)
        self._prev_vel_world: np.ndarray | None = None
        base = env.unwrapped
        h, w = int(base.IMG_RES[1]), int(base.IMG_RES[0])
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(
                    low=0, high=255, shape=(h, w, 3), dtype=np.uint8
                ),
                "imu": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
                ),
            }
        )

    def reset(self, *, seed=None, options=None):
        self._prev_vel_world = None
        obs, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs), info

    def observation(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.ndim != 4 or obs.shape[0] < 1:
            raise ValueError(f"VisionImuDictWrapper expected (1,H,W,C) image obs, got {obs.shape}")
        rgb = obs[0, :, :, :3]
        img = np.clip(np.round(rgb), 0, 255).astype(np.uint8)

        base = self.env.unwrapped
        state = np.asarray(base._getDroneStateVector(0), dtype=np.float64)
        quat = state[3:7]
        R = np.array(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
        vel_w = state[10:13]
        ang_w = state[13:16]
        dt = float(getattr(base, "CTRL_TIMESTEP", 1.0 / 30.0))
        g_w = np.array([0.0, 0.0, -9.81], dtype=np.float64)

        if self._prev_vel_world is None:
            acc_b = np.zeros(3, dtype=np.float64)
        else:
            a_w = (vel_w - self._prev_vel_world) / max(dt, 1e-6)
            a_meas_w = a_w - g_w
            acc_b = (R.T @ a_meas_w.reshape(3, 1)).reshape(3)
        self._prev_vel_world = vel_w.copy()

        omega_b = (R.T @ ang_w.reshape(3, 1)).reshape(3)
        imu = np.concatenate([acc_b, omega_b]).astype(np.float32)
        if self._imu_noise_std > 0.0:
            rng = getattr(self, "np_random", None)
            if rng is not None:
                noise = rng.standard_normal(6).astype(np.float32)
            else:
                noise = np.random.standard_normal(6).astype(np.float32)
            imu = imu + self._imu_noise_std * noise
        return {"image": img, "imu": imu}


class FlattenRacingObs(gym.ObservationWrapper):
    """Flatten (1, D) observations to (D,) and fix observation_space."""

    def __init__(self, env: gym.Env, obs_dim: int = 36):
        super().__init__(env)
        self._obs_dim = obs_dim
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

    def observation(self, observation):
        return np.asarray(observation, dtype=np.float32).reshape(-1)


class FlattenRacingAction(gym.ActionWrapper):
    """Flatten (1, A) actions to (A,) for SB3; unflatten for the drone env."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        shp = env.action_space.shape
        if len(shp) == 2 and shp[0] == 1:
            self.action_space = spaces.Box(
                low=env.action_space.low[0],
                high=env.action_space.high[0],
                shape=(shp[1],),
                dtype=np.float32,
            )
        else:
            self.action_space = env.action_space

    def action(self, act):
        a = np.asarray(act, dtype=np.float32).reshape(-1)
        return a.reshape(1, -1)


class RacingEpisodicSeedWrapper(gym.Wrapper):
    """Distinct RNG stream per worker; new seed each episode if SB3 passes none."""

    def __init__(self, env: gym.Env, base_seed: int, rank: int):
        super().__init__(env)
        self._base = int(base_seed) + int(rank) * 100_003
        self._ep = 0

    def reset(self, seed=None, options=None):
        opts = dict(options or {})
        if seed is None:
            seed = int(self._base + self._ep)
        self._ep += 1
        return self.env.reset(seed=seed, options=opts)
