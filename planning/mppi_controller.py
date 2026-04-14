"""
Run FlyThruGateProcedural episodes under MPPI (with PPO fallback on latency).
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import torch

from aigp.gru_dynamics import GRUDynamics
from planning.config import MPPI_DEFAULTS
from planning.costs import RacingCost, gate_tensors_from_racing_setup
from planning.mppi import MPPIPlanner
from ppo import ActorCritic


class MPPIController:
    def __init__(
        self,
        env,
        dynamics_model: GRUDynamics,
        ppo_policy: ActorCritic,
        cost_fn: RacingCost,
        mppi_config: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
        latency_budget_ms: float | None = None,
        state_dim: int = 36,
        action_dim: int = 4,
        action_std_init: float = 0.6,
        gate_positions_provider: Callable[[], dict[str, torch.Tensor]] | None = None,
    ):
        self.env = env
        self.dynamics = dynamics_model
        self.policy = ppo_policy
        self.cost_fn = cost_fn
        cfg = dict(MPPI_DEFAULTS)
        if mppi_config:
            cfg.update(mppi_config)
        self.latency_budget_ms = float(
            latency_budget_ms
            if latency_budget_ms is not None
            else cfg.get("latency_budget_ms", 20.0)
        )
        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dynamics.to(self.device)
        self.policy.to(self.device)
        self.planner = MPPIPlanner(
            self.dynamics,
            self.policy,
            cost_fn,
            K=cfg.get("K"),
            H=cfg.get("H"),
            sigma=cfg.get("sigma"),
            temperature=cfg.get("temperature"),
            action_dim=cfg.get("action_dim", action_dim),
            action_low=cfg.get("action_low", -1.0),
            action_high=cfg.get("action_high", 1.0),
            device=self.device,
        )
        self.state_dim = state_dim
        self.action_dim = action_dim
        self._h: torch.Tensor | None = None
        self._fallback_count = 0
        self._plan_count = 0
        self._plan_times_ms: list[float] = []
        self._gate_positions_provider = gate_positions_provider

    def reset_hidden(self) -> None:
        self._h = None
        self.planner.reset()

    def _gate_positions_torch(self) -> dict[str, torch.Tensor]:
        if self._gate_positions_provider is not None:
            return self._gate_positions_provider()
        return gate_tensors_from_racing_setup(
            self.env.racing_setup, device=self.device, dtype=torch.float32
        )

    def _ppo_action_numpy(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            st = torch.from_numpy(obs.reshape(1, -1)).float().to(self.device)
            a = self.policy.mean_action(st).view(-1).cpu().numpy()
        return a.astype(np.float32)

    def plan_action(self, obs: np.ndarray, info: dict) -> tuple[np.ndarray, dict]:
        next_idx = int(info.get("next_gate_idx", 0))
        st = torch.from_numpy(obs.reshape(1, -1)).float().to(self.device)
        gates = self._gate_positions_torch()
        t0 = time.perf_counter()
        a_t, _, plan_info = self.planner.plan(
            st,
            self._h,
            gates,
            next_idx,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._plan_times_ms.append(elapsed_ms)
        self._plan_count += 1
        plan_info["plan_time_ms"] = elapsed_ms

        if elapsed_ms > self.latency_budget_ms:
            self._fallback_count += 1
            a = self._ppo_action_numpy(obs)
            plan_info["fallback"] = True
            return a, plan_info
        plan_info["fallback"] = False
        return a_t.detach().cpu().numpy(), plan_info

    def step_hidden_with_executed(
        self, obs_before: np.ndarray, action_executed: np.ndarray
    ) -> None:
        with torch.no_grad():
            s = torch.from_numpy(obs_before.reshape(1, -1)).float().to(self.device)
            a = torch.from_numpy(action_executed.reshape(1, -1)).float().to(self.device)
            if self._h is None:
                self._h = torch.zeros(
                    1,
                    self.dynamics.hidden_size,
                    device=self.device,
                    dtype=torch.float32,
                )
            _, self._h = self.dynamics.predict(s, a, self._h)

    @staticmethod
    def _apply_gate_obs_noise(obs: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32).copy()
        flat = o.reshape(-1)
        if std > 0 and flat.size >= 36:
            flat[12:36] += rng.normal(0.0, std, size=24).astype(np.float32)
        return o

    def run_episode(
        self,
        reset_options: dict | None = None,
        render: bool = False,
        use_mppi: bool = True,
        obs_gate_noise_std: float = 0.0,
        obs_noise_seed: int | None = None,
    ) -> dict[str, Any]:
        self.reset_hidden()
        obs, info = self.env.reset(options=reset_options or {})
        rng = np.random.default_rng(
            obs_noise_seed if obs_noise_seed is not None else int(info.get("next_gate_idx", 0))
        )
        total_r = 0.0
        steps = 0
        crashed = False
        plan_times = []
        max_ep = int(max(3000, self.env.EPISODE_LEN_SEC * self.env.CTRL_FREQ * 3))

        for _ in range(max_ep):
            obs_before = obs.copy()
            obs_plan = self._apply_gate_obs_noise(obs, obs_gate_noise_std, rng)
            if use_mppi:
                act, pinfo = self.plan_action(obs_plan, info)
                if pinfo.get("plan_time_ms") is not None:
                    plan_times.append(pinfo["plan_time_ms"])
            else:
                act = self._ppo_action_numpy(obs_plan)
            obs, r, term, trunc, info = self.env.step(act.reshape(1, -1))
            if use_mppi:
                self.step_hidden_with_executed(obs_before, act)
            total_r += float(r)
            steps += 1
            if term or trunc:
                crashed = bool(self.env.collide or self.env.touching_ground)
                break

        gates_passed = sum(self.env.passing_flag)
        completed = bool(self.env.passing_flag[-1]) if self.env.num_gates else False
        mean_plan_ms = float(np.mean(plan_times)) if plan_times else 0.0
        fallback_rate = (
            self._fallback_count / max(self._plan_count, 1) if use_mppi else 0.0
        )
        return {
            "total_return": total_r,
            "gates_passed": int(gates_passed),
            "time_steps": steps,
            "crashed": crashed,
            "completed": completed,
            "gate_completion_rate": gates_passed / max(self.env.num_gates, 1),
            "mean_planning_time_ms": mean_plan_ms,
            "fallback_rate": fallback_rate,
        }

    def run_episode_backend(
        self,
        backend: Any,
        reset_options: dict | None = None,
        use_mppi: bool = True,
        obs_gate_noise_std: float = 0.0,
        obs_noise_seed: int | None = None,
    ) -> dict[str, Any]:
        """
        Same as ``run_episode`` but steps through ``interface.env_backend.PybulletBackend``.
        ``backend.env`` must be the same object as ``self.env``.
        """
        self.reset_hidden()
        obs, info = backend.reset(options=reset_options or {})
        rng = np.random.default_rng(
            obs_noise_seed if obs_noise_seed is not None else int(info.get("next_gate_idx", 0))
        )
        total_r = 0.0
        steps = 0
        crashed = False
        plan_times: list[float] = []
        max_ep = int(max(3000, self.env.EPISODE_LEN_SEC * self.env.CTRL_FREQ * 3))

        for _ in range(max_ep):
            obs_before = obs.copy()
            obs_plan = self._apply_gate_obs_noise(obs, obs_gate_noise_std, rng)
            if use_mppi:
                act, pinfo = self.plan_action(obs_plan, info)
                if pinfo.get("plan_time_ms") is not None:
                    plan_times.append(pinfo["plan_time_ms"])
            else:
                act = self._ppo_action_numpy(obs_plan)
            obs, r, term, trunc, info = backend.step(act)
            if use_mppi:
                self.step_hidden_with_executed(obs_before, act)
            total_r += float(r)
            steps += 1
            if term or trunc:
                crashed = bool(self.env.collide or self.env.touching_ground)
                break

        gates_passed = sum(self.env.passing_flag)
        completed = bool(self.env.passing_flag[-1]) if self.env.num_gates else False
        mean_plan_ms = float(np.mean(plan_times)) if plan_times else 0.0
        fallback_rate = (
            self._fallback_count / max(self._plan_count, 1) if use_mppi else 0.0
        )
        return {
            "total_return": total_r,
            "gates_passed": int(gates_passed),
            "time_steps": steps,
            "crashed": crashed,
            "completed": completed,
            "gate_completion_rate": gates_passed / max(self.env.num_gates, 1),
            "mean_planning_time_ms": mean_plan_ms,
            "fallback_rate": fallback_rate,
        }

    def benchmark(
        self,
        num_episodes: int = 50,
        difficulty: float = 0.5,
        seed: int = 42,
        track_seeds: list[int] | None = None,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        mppi_stats: list[dict] = []
        ppo_stats: list[dict] = []
        for ep in range(num_episodes):
            ts = (
                int(track_seeds[ep])
                if track_seeds is not None and ep < len(track_seeds)
                else int(rng.integers(0, 2**31 - 1))
            )
            opts = {"track_seed": ts}
            self.env.difficulty = float(difficulty)
            self._fallback_count = 0
            self._plan_count = 0
            mppi_stats.append(self.run_episode(reset_options=opts, use_mppi=True))
            self._fallback_count = 0
            self._plan_count = 0
            ppo_stats.append(self.run_episode(reset_options=opts, use_mppi=False))

        def _agg(rows: list[dict]) -> dict[str, float]:
            comp = sum(1 for r in rows if r["completed"])
            crash = sum(1 for r in rows if r["crashed"])
            gates = float(np.mean([r["gates_passed"] for r in rows]))
            ret = float(np.mean([r["total_return"] for r in rows]))
            t_comp = [r["time_steps"] for r in rows if r["completed"]]
            lap = float(np.mean(t_comp)) if t_comp else float("nan")
            fb = float(np.mean([r.get("fallback_rate", 0.0) for r in rows]))
            return {
                "completion_rate": comp / max(len(rows), 1),
                "crash_rate": crash / max(len(rows), 1),
                "mean_gates_passed": gates,
                "mean_return": ret,
                "mean_steps_completed": lap,
                "mean_fallback_rate": fb,
            }

        return {
            "mppi": _agg(mppi_stats),
            "ppo": _agg(ppo_stats),
            "num_episodes": num_episodes,
            "difficulty": difficulty,
            "seed": seed,
        }


def print_benchmark_table(res: dict[str, Any]) -> None:
    print("\n=== MPPI vs PPO (same track seeds) ===")
    for name in ("mppi", "ppo"):
        a = res[name]
        print(
            f"{name.upper():4}  completion={a['completion_rate']:.3f}  "
            f"crash={a['crash_rate']:.3f}  gates={a['mean_gates_passed']:.2f}  "
            f"return={a['mean_return']:.2f}  steps_if_done={a['mean_steps_completed']:.1f}"
            + (f"  fallback={a['mean_fallback_rate']:.3f}" if name == "mppi" else "")
        )
