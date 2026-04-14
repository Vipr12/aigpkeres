"""
Procedural gate racing: new track each reset, optional domain randomization.
"""
from __future__ import annotations

import pkg_resources
from typing import Any

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.FlyThruGateAvitary import (
    FlyThruGateAvitary,
    VISION_REWARD_COMPONENT_KEYS,
)
from gym_pybullet_drones.utils.enums import (
    ActionType,
    DroneModel,
    ObservationType,
    Physics,
)
from gym_pybullet_drones.utils.procedural_track import TrackConfig, generate_track


class FlyThruGateProcedural(FlyThruGateAvitary):
    """Random track each reset; DR optional; observation noise."""

    def __init__(
        self,
        drone_model=DroneModel.CF2X,
        initial_xyzs=None,
        initial_rpys=None,
        physics=Physics.PYB,
        pyb_freq: int = 240,
        ctrl_freq: int = 30,
        gui: bool = False,
        record: bool = False,
        obs: ObservationType = ObservationType.KIN,
        act: ActionType = ActionType.RPM,
        verbose: bool = False,
        difficulty: float = 0.35,
        curriculum_num_gates: int | None = None,
        track_cfg: TrackConfig | None = None,
        dr_enabled: bool = False,
        obs_noise_frac: float = 0.03,
        latency_ms_max: float = 30.0,
        vr_gate_pass_base: float = 50.0,
        vr_gate_progressive: float = 5.0,
        vr_completion_max: float = 300.0,
        vr_time_penalty: float = -0.02,
        vr_vel_align_gain: float = 0.12,
        vr_smoothness_gain: float = 0.008,
        vr_angvel_penalty: float = 0.004,
        vr_dist_scale: float = 1.0,
        vr_near_gate_gain: float = 0.0,
    ):
        self._procedural_track_ready = False
        super().__init__(
            drone_model=drone_model,
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=act,
            verbose=verbose,
            vr_gate_pass_base=vr_gate_pass_base,
            vr_gate_progressive=vr_gate_progressive,
            vr_completion_max=vr_completion_max,
            vr_time_penalty=vr_time_penalty,
            vr_vel_align_gain=vr_vel_align_gain,
            vr_smoothness_gain=vr_smoothness_gain,
            vr_angvel_penalty=vr_angvel_penalty,
            vr_dist_scale=vr_dist_scale,
            vr_near_gate_gain=vr_near_gate_gain,
        )
        self.difficulty = float(np.clip(difficulty, 0.0, 1.0))
        self.curriculum_num_gates = curriculum_num_gates
        self.track_cfg = track_cfg or TrackConfig()
        self.dr_enabled = dr_enabled
        self.obs_noise_frac = obs_noise_frac
        self.latency_ms_max = latency_ms_max

        self._rng = np.random.default_rng()
        self.num_gates = 4
        self._track_centers = np.zeros((4, 3))
        self._track_quats = np.zeros((4, 4))
        self._KF0 = float(self.KF)
        self._DRAG0 = np.copy(self.DRAG_COEFF)
        self._wind_world = np.zeros(3)
        self._thrust_scale = 1.0
        self._drag_scale = 1.0
        self._latency_steps = 0
        self._action_hist: list[np.ndarray] = []
        self._last_dr_meta: dict[str, Any] = {}
        self._last_track_meta: dict[str, Any] = {}
        # Replace fixed BaseRLAviary layout with first procedural sample
        self._procedural_track_ready = True
        self._sample_track_for_reset()
        p.resetSimulation(physicsClientId=self.CLIENT)
        self._housekeeping()
        self._updateAndStoreKinematicInformation()
        self.passing_flag = [False] * self.num_gates
        self.prev_pos = self._getDroneStateVector(0)[:3]

    def _sample_track_for_reset(self) -> None:
        track = generate_track(
            self._rng,
            self.difficulty,
            self.track_cfg,
            self.curriculum_num_gates,
        )
        self.racing_setup = track["racing_setup"]
        self.num_gates = int(track["num_gates"])
        self._passing_flag_len = self.num_gates
        self._track_centers = track["centers"]
        self._track_quats = track["quaternions"]
        self.EPISODE_LEN_SEC = float(max(15.0, 5.0 * self.num_gates))
        self._last_track_meta = {
            "segment_horiz_turns_deg": np.asarray(
                track.get("segment_horiz_turns_deg", []), dtype=np.float64
            ),
            "segment_dz": np.asarray(track.get("segment_dz", []), dtype=np.float64),
            "difficulty": float(track.get("difficulty", self.difficulty)),
        }

    def _apply_track_from_dict(self, track: dict[str, Any]) -> None:
        """Apply a full track dict (as returned by generate_track / make_straight_track)."""
        rs = track["racing_setup"]
        if isinstance(rs, dict):
            racing_setup: dict[int, list] = {}
            for k, v in rs.items():
                racing_setup[int(k)] = v
        else:
            racing_setup = dict(rs)
        self.racing_setup = racing_setup
        self.num_gates = int(track["num_gates"])
        self._passing_flag_len = self.num_gates
        self._track_centers = np.asarray(track["centers"], dtype=np.float64)
        self._track_quats = np.asarray(track["quaternions"], dtype=np.float64)
        self.EPISODE_LEN_SEC = float(max(15.0, 5.0 * self.num_gates))
        meta = {
            "segment_horiz_turns_deg": np.asarray(
                track.get("segment_horiz_turns_deg", []), dtype=np.float64
            ),
            "segment_dz": np.asarray(track.get("segment_dz", []), dtype=np.float64),
            "difficulty": float(track.get("difficulty", self.difficulty)),
        }
        self._last_track_meta = meta

    def _next_gate_index(self) -> int:
        for i in range(self.num_gates):
            if not self.passing_flag[i]:
                return i
        return max(0, self.num_gates - 1)

    def _sample_domain_randomization(self) -> None:
        meta: dict[str, Any] = {}
        if not self.dr_enabled:
            self.KF = self._KF0
            self.DRAG_COEFF = np.copy(self._DRAG0)
            self._wind_world = np.zeros(3)
            self._latency_steps = 0
            self._last_dr_meta = meta
            return
        self._thrust_scale = float(self._rng.uniform(0.8, 1.2))
        self._drag_scale = float(self._rng.uniform(0.85, 1.15))
        self.KF = self._KF0 * self._thrust_scale
        self.DRAG_COEFF = self._DRAG0 * self._drag_scale
        mag = float(self._rng.uniform(0.0, 2.0))
        self._wind_world = self._rng.normal(0.0, 1.0, size=3).astype(np.float64)
        n = np.linalg.norm(self._wind_world)
        if n > 1e-6:
            self._wind_world = self._wind_world / n * mag
        else:
            self._wind_world = np.zeros(3)
        self._latency_steps = int(
            self._rng.integers(0, int(self.latency_ms_max * self.CTRL_FREQ / 1000.0) + 1)
        )
        meta = {
            "thrust_scale": self._thrust_scale,
            "drag_scale": self._drag_scale,
            "wind_world": self._wind_world.copy(),
            "latency_steps": self._latency_steps,
        }
        self._last_dr_meta = meta

    def reset(self, seed: int | None = None, options: dict | None = None):
        options = options or {}
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options.get("track") is not None:
            self._apply_track_from_dict(options["track"])
        elif options.get("track_seed") is not None:
            self._rng = np.random.default_rng(int(options["track_seed"]))
            self._sample_track_for_reset()
            self._last_track_meta = {}
        else:
            self._sample_track_for_reset()
        self._sample_domain_randomization()
        self._action_hist = []
        obs, info = super().reset(seed=seed, options=options)
        self.prev_pos = self._getDroneStateVector(0)[:3]
        if isinstance(info, dict):
            info.update(
                {
                    "num_gates": self.num_gates,
                    "difficulty": self.difficulty,
                    "track_difficulty": float(
                        self._last_track_meta.get("difficulty", self.difficulty)
                    ),
                    "dr": self._last_dr_meta,
                    "next_gate_idx": self._next_gate_index(),
                }
            )
        return obs, info

    def _addObstacles(self):
        super(FlyThruGateAvitary, self)._addObstacles()
        if not getattr(self, "_procedural_track_ready", False):
            return
        gate_path = pkg_resources.resource_filename(
            "gym_pybullet_drones", "assets/gate.urdf"
        )
        ids = []
        for i in range(self.num_gates):
            gid = p.loadURDF(
                gate_path,
                self._track_centers[i],
                self._track_quats[i],
                physicsClientId=self.CLIENT,
            )
            ids.append(gid)
        self.GATE_IDs = np.array(ids, dtype=np.int32)

    def _physics(self, rpm, nth_drone):
        super()._physics(rpm, nth_drone)
        if self.dr_enabled and np.linalg.norm(self._wind_world) > 1e-6:
            p.applyExternalForce(
                self.DRONE_IDS[nth_drone],
                4,
                forceObj=list(self._wind_world * self.M * 0.08),
                posObj=[0, 0, 0],
                flags=p.WORLD_FRAME,
                physicsClientId=self.CLIENT,
            )

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        ang_vel = state[13:16]
        cur_dist = 0.0
        prev_dist = 0.0
        for i, key in enumerate(self.racing_setup.keys()):
            if self.passing_flag[i]:
                continue
            cur_dist = np.linalg.norm(np.array(self.racing_setup[key][0]) - state[:3])
            prev_dist = np.linalg.norm(np.array(self.racing_setup[key][0]) - self.prev_pos)
            break
        self.prev_pos = state[:3]
        # Yaw discipline (no roll/pitch truncation — see _computeTruncated): penalize body z angular rate,
        # with extra cost for fast spins so circular flight is expensive.
        wz = float(ang_vel[2])
        yaw_rate_pen = 0.012 * abs(wz) + 0.002 * (wz * wz)
        on_way_reward = prev_dist - cur_dist - 0.001 * np.linalg.norm(ang_vel) - yaw_rate_pen

        passing = False
        passed_gate_index: int | None = None

        for i, key in enumerate(self.racing_setup.keys()):

            if self.passing_flag[i]:

                continue

            corners = np.array(self.racing_setup[key][1:5])

            mn = corners.min(axis=0)

            mx = corners.max(axis=0)

            pos = state[:3]

            if np.all(mn < pos) and np.all(pos < mx):

                passing = True
                passed_gate_index = int(i)

                self.passing_flag[i] = True

                break

        self.collide = False

        for i in range(self.num_gates):

            contact_points = p.getContactPoints(

                bodyA=self.DRONE_IDS[0],

                bodyB=self.GATE_IDs[i],

                physicsClientId=self.CLIENT,

            )

            if len(contact_points) != 0:

                self.collide = True

                break

        ground_cp = p.getContactPoints(

            bodyA=self.DRONE_IDS[0],

            bodyB=self.PLANE_ID,

            physicsClientId=self.CLIENT,

        )

        touching_ground_raw = len(ground_cp) != 0
        ground_timeout = self._update_ground_touch_timeout(touching_ground_raw)
        self.touching_ground = self._effective_ground_contact(state, touching_ground_raw)
        ground_event = bool(self.touching_ground or ground_timeout)

        time_pen = -0.0001 * (self.step_counter / self.PYB_FREQ)

        if self.OBS_TYPE == ObservationType.RGB:
            elapsed = self.step_counter / float(self.PYB_FREQ)
            reward, comps = self._vision_terminal_reward_and_components(
                state,
                passing=passing,
                passed_gate_index=passed_gate_index,
                cur_dist=cur_dist,
                prev_dist=prev_dist,
                collide=self.collide,
                ground=ground_event,
                elapsed_sec=elapsed,
                episode_len_sec=float(self.EPISODE_LEN_SEC),
                num_gates=int(self.num_gates),
            )
            self._accumulate_vision_reward_components(comps)
            if passing and self.verbose:
                print("passing")
                print(state[:3])
                print(self.passing_flag)
            if self.collide and self.verbose:
                print("collide")
                print(state[:3])
            return reward

        if passing:

            if self.verbose:

                print("passing")

                print(state[:3])

                print(self.passing_flag)

            completion_bonus = 1000.0 if all(self.passing_flag) else 0.0
            reward = 10.0 + completion_bonus + time_pen

        elif self.collide:

            if self.verbose:

                print("collide")

                print(state[:3])

            reward = -50.0 + time_pen

        elif ground_event:

            reward = -50.0 + time_pen

        else:

            reward = on_way_reward + time_pen

        return reward



    def _computeTruncated(self):

        state = self._getDroneStateVector(0)

        # Intentionally no roll/pitch (tilt) angle truncation — allow full attitude for racing.

        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:

            return True

        margin = 8.0

        cmin = self._track_centers.min(axis=0) - margin

        cmax = self._track_centers.max(axis=0) + margin

        p = state[:3]

        if np.any(p < cmin) or np.any(p > cmax):

            return True

        return False



    def _computeTerminated(self):

        if self.num_gates == 0:

            return True

        if self.passing_flag[self.num_gates - 1] or self.collide or self.touching_ground or self._ground_touch_timeout_hit:

            return True

        return False



    def _computeObs(self):

        if self.OBS_TYPE != ObservationType.KIN:

            return super()._computeObs()

        obs = self._getDroneStateVector(0)

        rot_matrix = np.array(p.getMatrixFromQuaternion(obs[3:7]))

        obs_quad = list(obs[10:13]) + list(rot_matrix.reshape(-1))

        next_idx: list[int] = []

        for i in range(self.num_gates):

            if not self.passing_flag[i]:

                next_idx.append(i)

                if len(next_idx) >= 2:

                    break

        while len(next_idx) < 2:

            next_idx.append(next_idx[-1] if next_idx else 0)

        for j in range(2):

            key = next_idx[j]

            for k in range(1, 5):

                rp = np.array(self.racing_setup[key][k]) - obs[:3]

                obs_quad.extend(list(rp))

        obs_quad = obs_quad[:36]

        while len(obs_quad) < 36:

            obs_quad.append(0.0)

        obs_36 = np.expand_dims(np.array(obs_quad, dtype=np.float32), axis=0)

        return obs_36



    def _computeInfo(self):

        info = {
            "answer": 42,
            "num_gates": self.num_gates,
            "dr": self._last_dr_meta,
            "next_gate_idx": self._next_gate_index(),
            "track_difficulty": float(
                self._last_track_meta.get("difficulty", self.difficulty)
            ),
        }

        return info



    def step(self, action):

        a = np.asarray(action, dtype=np.float32)

        if self._latency_steps > 0:

            self._action_hist.append(a.reshape(-1).copy())

            if len(self._action_hist) <= self._latency_steps:

                delayed = self._action_hist[0]

            else:

                delayed = self._action_hist[-(self._latency_steps + 1)]

            a_delayed = delayed.reshape(a.shape)

        else:

            a_delayed = a

        obs, r, term, trunc, info = super().step(a_delayed)

        # Domain-randomized observation noise is only defined for kinematic vectors.
        if (
            self.dr_enabled
            and self.obs_noise_frac > 0
            and self.OBS_TYPE == ObservationType.KIN
        ):

            noise = self._rng.normal(0.0, self.obs_noise_frac, size=obs.shape).astype(

                np.float32

            )

            obs = obs + noise

        if isinstance(info, dict):

            info.setdefault("dr", self._last_dr_meta)
            info["next_gate_idx"] = self._next_gate_index()
            if term or trunc:
                gp = int(sum(self.passing_flag))
                ng = int(self.num_gates)
                info["gates_passed"] = gp
                info["num_gates"] = ng
                info["completed"] = int(ng > 0 and gp >= ng)
                info["terminated"] = int(term)
                info["truncated"] = int(trunc)
                info["time_oob_trunc"] = int(trunc)
                if self.OBS_TYPE == ObservationType.RGB:
                    totals = self.get_vision_reward_episode_totals()
                    info["reward_components_episode"] = {
                        k: float(totals.get(k, 0.0)) for k in VISION_REWARD_COMPONENT_KEYS
                    }
                    for k in VISION_REWARD_COMPONENT_KEYS:
                        info[f"rew_sum_{k}"] = float(totals.get(k, 0.0))

        return obs, r, term, trunc, info