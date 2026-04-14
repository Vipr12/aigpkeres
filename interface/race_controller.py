"""
Full async race loop: MAVLink telemetry + camera -> perception -> kin state -> MPPI/PPO -> commands.

``SafetyMonitor`` / ``OnlineDynamicsModel`` are optional hooks (stubs if absent).
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from interface.drone_state import DroneState
from interface.mavlink_client import MAVLinkClient
from interface.mavsdk_types import ned_to_racing_frame
from perception.gate_detector import GateDetector
from perception.gate_tracker import GateTracker
from perception.state_vector_adapter import build_kin_observation

from planning.config import MPPI_DEFAULTS
from planning.costs import RacingCost
from planning.loaders import load_actor_critic, load_gru_dynamics
from planning.mppi import MPPIPlanner


class SafetyMonitorStub:
    def check(self, _state: np.ndarray, _action: np.ndarray) -> np.ndarray:
        return _action


class OnlineAdaptStub:
    def record(self, *_a: Any, **_k: Any) -> None:
        pass

    def maybe_step(self) -> None:
        pass


class RaceController:
    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        self.command_rate_hz = float(config.get("command_rate_hz", 50.0))
        self.client = MAVLinkClient(
            connection_string=config.get("connection_string", "udpin://0.0.0.0:14540"),
            command_rate_hz=self.command_rate_hz,
            thrust_hover=float(config.get("thrust_hover", 0.55)),
            rate_scale_rad_per_norm=float(config.get("rate_scale_rad_per_norm", 1.5)),
        )
        self.detector = GateDetector(
            model_path=config.get("gate_detector_path"),
            conf_threshold=float(config.get("det_conf", 0.35)),
        )
        self.tracker = GateTracker(
            gate_width_m=float(config.get("gate_width_m", 1.0)),
            gate_height_m=float(config.get("gate_height_m", 1.0)),
        )
        device = str(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.device = torch.device(device)
        dyn_path = config.get("dynamics_model_path", "log_dir/dynamics_ckpt/gru_dynamics_best.pt")
        pol_path = config.get("ppo_policy_path", "log_dir/racing2/final_ppo_drone.pth")
        self.dynamics = load_gru_dynamics(dyn_path, device)
        self.policy = load_actor_critic(pol_path, 36, 4, 0.6, device)
        mcfg = dict(MPPI_DEFAULTS)
        mcfg.update(config.get("mppi_config") or {})
        self.planner = MPPIPlanner(
            self.dynamics,
            self.policy,
            RacingCost(),
            K=mcfg.get("K"),
            H=mcfg.get("H"),
            sigma=mcfg.get("sigma"),
            temperature=mcfg.get("temperature"),
            action_dim=mcfg.get("action_dim", 4),
            action_low=mcfg.get("action_low", -1.0),
            action_high=mcfg.get("action_high", 1.0),
            device=self.device,
        )
        self.use_mppi = bool(config.get("use_mppi", True))
        self._h: torch.Tensor | None = None
        self._K = np.asarray(config.get("camera_matrix", np.eye(3)), dtype=np.float64).reshape(3, 3)
        _gs = config.get("gate_size_meters", (1.0, 1.0))
        if isinstance(_gs, (list, tuple)) and len(_gs) >= 2:
            self._gate_size = (float(_gs[0]), float(_gs[1]))
        else:
            self._gate_size = (1.0, 1.0)
        self._thrust_scale = config.get("thrust_from_action", "affine_centered")
        self.safety = SafetyMonitorStub()
        self.online = OnlineAdaptStub()
        self._running = False
        self._diag: list[dict[str, Any]] = []

    def _action_to_mavlink(self, a: np.ndarray) -> tuple[float, np.ndarray]:
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        if a.size < 4:
            a = np.pad(a, (0, 4 - a.size))
        if self._thrust_scale == "affine_centered":
            thrust = float(np.clip(0.5 + 0.5 * a[0], 0.0, 1.0))
            rates = a[1:4].astype(np.float32)
        else:
            thrust = float(np.clip(a[0], 0.0, 1.0))
            rates = a[1:4].astype(np.float32)
        return thrust, rates

    def _dronestate_racing(self, raw: DroneState) -> DroneState:
        p, v, q = ned_to_racing_frame(raw.position, raw.velocity, raw.orientation)
        return DroneState(
            position=p,
            velocity=v,
            orientation=q,
            angular_velocity=raw.angular_velocity,
            acceleration=raw.acceleration,
            timestamp_ms=raw.timestamp_ms,
            position_valid=raw.position_valid,
            attitude_valid=raw.attitude_valid,
            imu_valid=raw.imu_valid,
        )

    async def run(self) -> None:
        await self.client.connect()
        self._running = True
        try:
            await self._run_control_body()
        finally:
            self._running = False
            await self.client.close()

    async def _run_control_body(self) -> None:
        self.tracker.reset()
        self._h = None
        self.planner.reset()
        target_dt = 1.0 / self.command_rate_hz
        t_run = time.monotonic()
        max_dur = float(self.config.get("max_duration_s", 480.0))
        while self._running and (time.monotonic() - t_run < max_dur):
            t0 = time.monotonic()
            raw = await self.client.get_telemetry()
            frame = await self.client.get_camera_frame()
            drone_r = self._dronestate_racing(raw)
            dets = self.detector.detect_and_estimate_pose(
                frame, self._K, self._gate_size, drone_attitude=drone_r.orientation
            )
            drone_c, _meta = self.tracker.update(drone_r, dets)
            corners = self.tracker.get_next_gate_corners(2)
            if len(corners) < 2:
                corners.extend([np.zeros((4, 3))] * (2 - len(corners)))
            kin = build_kin_observation(drone_c, corners[0], corners[1])
            st = torch.from_numpy(kin.reshape(1, -1)).float().to(self.device)
            gates = self.tracker.to_gate_positions_torch(self.device, torch.float32)
            if gates["centers"].shape[0] == 0:
                await self.client.send_attitude_command(
                    self.client.thrust_hover_default, np.zeros(3, dtype=np.float32)
                )
                await asyncio.sleep(target_dt)
                continue
            next_idx = int(min(self.tracker.next_gate_idx, max(gates["centers"].shape[0] - 1, 0)))
            if self.use_mppi:
                a_t, self._h, _pinfo = self.planner.plan(st, self._h, gates, next_idx)
                act = a_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
            else:
                with torch.no_grad():
                    act = (
                        self.policy.mean_action(st).view(-1).cpu().numpy().astype(np.float32)
                    )
            act = self.safety.check(kin.reshape(-1), act)
            thrust, rates = self._action_to_mavlink(act)
            await self.client.send_attitude_command(thrust, rates)
            self.online.record()
            elapsed = time.monotonic() - t0
            sleep_time = max(0.0, target_dt - elapsed)
            if sleep_time == 0.0 and elapsed > target_dt:
                pass
            await asyncio.sleep(sleep_time)

    async def run_with_diagnostics(self, log_path: str | Path | None = None) -> None:
        self._diag.clear()
        await self.client.connect()
        self._running = True
        try:
            self.tracker.reset()
            self._h = None
            self.planner.reset()
            target_dt = 1.0 / self.command_rate_hz
            t_run = time.monotonic()
            max_dur = float(self.config.get("max_duration_s", 480.0))
            while self._running and (time.monotonic() - t_run < max_dur):
                t0 = time.monotonic()
                raw = await self.client.get_telemetry()
                frame = await self.client.get_camera_frame()
                t_tel = time.monotonic()
                drone_r = self._dronestate_racing(raw)
                dets = self.detector.detect_and_estimate_pose(
                    frame, self._K, self._gate_size, drone_attitude=drone_r.orientation
                )
                t_det = time.monotonic()
                drone_c, meta = self.tracker.update(drone_r, dets)
                corners = self.tracker.get_next_gate_corners(2)
                if len(corners) < 2:
                    corners.extend([np.zeros((4, 3))] * (2 - len(corners)))
                kin = build_kin_observation(drone_c, corners[0], corners[1])
                st = torch.from_numpy(kin.reshape(1, -1)).float().to(self.device)
                gates = self.tracker.to_gate_positions_torch(self.device, torch.float32)
                if gates["centers"].shape[0] == 0:
                    await self.client.send_attitude_command(
                        self.client.thrust_hover_default, np.zeros(3, dtype=np.float32)
                    )
                    await asyncio.sleep(target_dt)
                    continue
                next_idx = int(
                    min(self.tracker.next_gate_idx, max(gates["centers"].shape[0] - 1, 0))
                )
                t_plan0 = time.perf_counter()
                if self.use_mppi:
                    a_t, self._h, pinfo = self.planner.plan(st, self._h, gates, next_idx)
                    act = a_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
                else:
                    pinfo = {}
                    with torch.no_grad():
                        act = (
                            self.policy.mean_action(st)
                            .view(-1)
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                plan_ms = (time.perf_counter() - t_plan0) * 1000.0
                act = self.safety.check(kin.reshape(-1), act)
                thrust, rates = self._action_to_mavlink(act)
                await self.client.send_attitude_command(thrust, rates)
                loop_ms = (time.monotonic() - t0) * 1000.0
                self._diag.append(
                    {
                        "loop_ms": loop_ms,
                        "plan_ms": plan_ms,
                        "n_dets": len(dets),
                        "tel_ms": (t_tel - t0) * 1000.0,
                        "det_ms": (t_det - t_tel) * 1000.0,
                        "meta": meta,
                    }
                )
                elapsed = time.monotonic() - t0
                await asyncio.sleep(max(0.0, target_dt - elapsed))

            if log_path:
                p = Path(log_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                import json

                p.write_text(json.dumps(self._diag[:5000], indent=2), encoding="utf-8")
        finally:
            self._running = False
            await self.client.close()

    def stop(self) -> None:
        self._running = False
