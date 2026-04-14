"""Stable-Baselines3 callbacks for shared-model gate racing training."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback

from gym_pybullet_drones.envs.FlyThruGateAvitary import VISION_REWARD_COMPONENT_KEYS

from aigp.dynamics_replay_buffer import DynamicsReplayBuffer
from aigp.sb3_compat import export_actor_critic_torch_for_mppi


class DynamicsReplayCallback(BaseCallback):
    """Fill DynamicsReplayBuffer from vectorized rollout data after each rollout."""

    def __init__(self, replay_buffer: DynamicsReplayBuffer, verbose: int = 0):
        super().__init__(verbose)
        self.replay_buffer = replay_buffer

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if isinstance(self.model.observation_space, spaces.Dict):
            return
        rb = self.model.rollout_buffer
        if not getattr(rb, "full", False):
            return
        last_obs = self.model._last_obs
        if last_obs is None:
            return
        for step in range(rb.buffer_size):
            for e in range(rb.n_envs):
                s = np.asarray(rb.observations[step, e], dtype=np.float32).reshape(-1)
                a = np.asarray(rb.actions[step, e], dtype=np.float32).reshape(-1)
                if step < rb.buffer_size - 1:
                    ns = np.asarray(rb.observations[step + 1, e], dtype=np.float32).reshape(
                        -1
                    )
                    done = bool(rb.episode_starts[step + 1, e] > 0.5)
                else:
                    ns = np.asarray(last_obs[e], dtype=np.float32).reshape(-1)
                    done = bool(self.model._last_episode_starts[e])
                self.replay_buffer.push(s, a, ns, done)
        return None


class EpisodeStatsCsvCallback(BaseCallback):
    """Append episode_stats.csv rows when VecMonitor reports finished episodes."""

    def __init__(self, ep_file, start_episode: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self._ep_file = ep_file
        self._episode_idx = start_episode

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if info is None or "episode" not in info:
                continue
            ep_r = float(info["episode"]["r"])
            gates_passed = int(info.get("gates_passed", 0))
            num_gates = int(info.get("num_gates", 0))
            completed = int(info.get("completed", 0))
            terminated = int(info.get("terminated", 0))
            # Gymnasium "truncated" = time limit / OOB — not roll/pitch (see FlyThruGate envs).
            time_oob_trunc = int(info.get("time_oob_trunc", info.get("truncated", 0)))
            ts = int(self.num_timesteps)
            rew_parts = ",".join(
                f"{float(info.get(f'rew_sum_{k}', 0.0)):.6f}"
                for k in VISION_REWARD_COMPONENT_KEYS
            )
            self._ep_file.write(
                f"{self._episode_idx},{ts},{ep_r:.6f},{gates_passed},{num_gates},"
                f"{completed},{terminated},{time_oob_trunc},{rew_parts}\n"
            )
            self._ep_file.flush()
            self._episode_idx += 1
            if self.verbose:
                rc = info.get("reward_components_episode")
                if isinstance(rc, dict) and rc:
                    print(
                        "[EpisodeStats] rew_components_episode:",
                        " ".join(f"{k}={rc[k]:.2f}" for k in VISION_REWARD_COMPONENT_KEYS),
                    )
        return True


class PpoRewardLogCallback(BaseCallback):
    """Periodic mean rollout reward -> PPO_log.csv (compatible with older tooling)."""

    def __init__(self, log_f, log_every_steps: int, verbose: int = 0):
        super().__init__(verbose)
        self._log_f = log_f
        self._log_every = max(int(log_every_steps), 1)
        self._next_log_at = self._log_every

    def _on_rollout_end(self) -> None:
        rb = self.model.rollout_buffer
        if not getattr(rb, "full", False):
            return None
        ts = int(self.num_timesteps)
        if ts < self._next_log_at:
            return None
        mr = float(np.mean(rb.rewards))
        self._log_f.write(f"0,{ts},{mr:.4f}\n")
        self._log_f.flush()
        while self._next_log_at <= ts:
            self._next_log_at += self._log_every
        return None

    def _on_step(self) -> bool:
        return True


class MppiVizCallback(BaseCallback):
    """Periodic SB3 save + export ActorCritic .pth + visualize_mppi subprocess."""

    def __init__(
        self,
        viz_every: int,
        run_dir: Path,
        run_name: str,
        viz_dynamics_ckpt: str,
        viz_out_dir: str,
        root: Path,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.viz_every = int(viz_every)
        self.run_dir = Path(run_dir)
        self.run_name = run_name
        self.viz_dynamics_ckpt = viz_dynamics_ckpt
        self.viz_out_dir = viz_out_dir
        self.root = Path(root)
        self._last_viz = 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if isinstance(self.model.observation_space, spaces.Dict):
            return None
        if self.viz_every <= 0:
            return None
        ts = int(self.num_timesteps)
        if ts - self._last_viz < self.viz_every:
            return None
        zip_path = self.run_dir / f"viz_{ts}_sb3_ppo.zip"
        self.model.save(str(zip_path))
        ppo_export = self.run_dir / f"viz_{ts}_ppo_drone.pth"
        export_actor_critic_torch_for_mppi(
            zip_path,
            ppo_export,
            action_std_fallback=0.6,
            device="cpu",
        )
        viz_out = Path(self.viz_out_dir) / self.run_name / f"step_{ts:08d}.png"
        viz_out.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(self.root / "scripts" / "visualize_mppi.py"),
                    "--ppo",
                    str(ppo_export),
                    "--dynamics",
                    self.viz_dynamics_ckpt,
                    "--out",
                    str(viz_out),
                ],
                check=False,
            )
            if self.verbose:
                print("Saved MPPI visualization:", viz_out)
        except Exception as ex:
            print("Visualization step failed:", ex)
        self._last_viz = ts
        return None


class ReplayPeriodicSaveCallback(BaseCallback):
    def __init__(self, replay_buffer: DynamicsReplayBuffer, path: str, every: int, verbose: int = 0):
        super().__init__(verbose)
        self.replay_buffer = replay_buffer
        self.path = path
        self.every = int(every)
        self._last = 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if self.every <= 0 or len(self.replay_buffer) == 0:
            return None
        ts = int(self.num_timesteps)
        if ts - self._last < self.every:
            return None
        self.replay_buffer.save(self.path)
        self._last = ts
        if self.verbose:
            print(
                "Periodic replay save:",
                self.path,
                "transitions:",
                len(self.replay_buffer),
            )
        return None


class WallTimeStopCallback(BaseCallback):
    """Stop ``model.learn`` after a wall-clock duration (checked every env step)."""

    def __init__(self, max_seconds: float, verbose: int = 0):
        super().__init__(verbose)
        self.max_seconds = float(max_seconds)
        self._t0 = time.perf_counter()

    def _on_step(self) -> bool:
        if time.perf_counter() - self._t0 >= self.max_seconds:
            if self.verbose:
                elapsed = time.perf_counter() - self._t0
                print(
                    f"WallTimeStopCallback: limit {self.max_seconds:.0f}s reached "
                    f"(elapsed {elapsed:.0f}s). Stopping training."
                )
            return False
        return True
