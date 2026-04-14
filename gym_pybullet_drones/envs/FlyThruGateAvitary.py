import os
import numpy as np
import pybullet as p
import pkg_resources

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

# Keys for vision-only (RGB) reward decomposition / logging.
VISION_REWARD_COMPONENT_KEYS: tuple[str, ...] = (
    "gate_pass",
    "completion",
    "collision",
    "distance_progress",
    "vel_alignment",
    "stall_penalty",
    "low_altitude",
    "yaw_spin_excess",
    "time_penalty",
    "smoothness",
    "ang_vel_penalty",
    "near_gate",
)


class FlyThruGateAvitary(BaseRLAviary):
    """Single agent RL problem: fly through a gate."""

    ################################################################################

    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int=240,
                 ctrl_freq: int=30,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN,
                 act: ActionType=ActionType.RPM,
                 verbose: bool=False,
                 # Vision (RGB) reward coefficients — kinematic mode ignores these.
                 vr_gate_pass_base: float = 50.0,
                 vr_gate_progressive: float = 5.0,
                 vr_completion_max: float = 300.0,
                 vr_time_penalty: float = -0.02,
                 vr_vel_align_gain: float = 0.30,
                 vr_smoothness_gain: float = 0.008,
                 vr_angvel_penalty: float = 0.004,
                 vr_yaw_spin_rate_limit_rps: float = np.deg2rad(6.0),
                 vr_yaw_spin_excess_gain: float = 0.6,
                 vr_dist_scale: float = 2.5,
                 vr_near_gate_gain: float = 0.0,
                 ):
        """Initialization of a single agent RL environment.

        Using the generic single agent RL superclass.

        Parameters
        ----------
        drone_model : DroneModel, optional
            The desired drone type (detailed in an .urdf file in folder `assets`).
        initial_xyzs: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial XYZ position of the drones.
        initial_rpys: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial orientations of the drones (in radians).
        physics : Physics, optional
            The desired implementation of PyBullet physics/custom dynamics.
        freq : int, optional
            The frequency (Hz) at which the physics engine steps.
        aggregate_phy_steps : int, optional
            The number of physics steps within one call to `BaseAviary.step()`.
        gui : bool, optional
            Whether to use PyBullet's GUI.
        record : bool, optional
            Whether to save a video of the simulation in folder `files/videos/`.
        obs : ObservationType, optional
            The type of observation space (kinematic information or vision)
        act : ActionType, optional
            The type of action space (1 or 3D; RPMS, thurst and torques, or waypoint with PID control)
        vr_gate_pass_base : float, optional
            Base bonus when passing a gate (vision / RGB only).
        vr_gate_progressive : float, optional
            Extra bonus per gate index (0-based) on pass (vision / RGB only).
        vr_completion_max : float, optional
            Max completion bonus when all gates cleared, scaled by remaining episode time.
        vr_time_penalty : float, optional
            Per-control-step time penalty (typically negative).
        vr_vel_align_gain : float, optional
            Gain on velocity projected toward the next gate center.
        vr_smoothness_gain : float, optional
            Penalty gain on L2 norm of action change vs previous step.
        vr_angvel_penalty : float, optional
            Coefficient on uniform angular velocity magnitude (penalty).
        vr_yaw_spin_rate_limit_rps : float, optional
            Soft rate cap on yaw spin; corresponds to 360 deg/min by default.
        vr_yaw_spin_excess_gain : float, optional
            Penalty gain for yaw-rate magnitude above vr_yaw_spin_rate_limit_rps.
        vr_dist_scale : float, optional
            Scale on (prev_dist - cur_dist) toward the next gate.
        vr_near_gate_gain : float, optional
            Optional proximity shaping near gate opening (0 disables).

        """
        self.EPISODE_LEN_SEC = 10
        # Ground-start training: spawn on the plane and only treat
        # ground contact as a crash after first lift-off.
        if initial_xyzs is None:
            initial_xyzs = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        super().__init__(drone_model=drone_model,
                         num_drones = 1,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act
                         )
        self.collide = False
        self.touching_ground = False
        self.verbose = verbose
        self._vr_gate_pass_base = float(vr_gate_pass_base)
        self._vr_gate_progressive = float(vr_gate_progressive)
        self._vr_completion_max = float(vr_completion_max)
        self._vr_time_penalty = float(vr_time_penalty)
        self._vr_vel_align_gain = float(vr_vel_align_gain)
        self._vr_smoothness_gain = float(vr_smoothness_gain)
        self._vr_angvel_penalty = float(vr_angvel_penalty)
        self._vr_yaw_spin_rate_limit_rps = float(vr_yaw_spin_rate_limit_rps)
        self._vr_yaw_spin_excess_gain = float(vr_yaw_spin_excess_gain)
        self._vr_dist_scale = float(vr_dist_scale)
        self._vr_near_gate_gain = float(vr_near_gate_gain)
        # Anti-idle shaping so the policy keeps moving after takeoff.
        self._vr_stall_speed_thresh = 0.28
        self._vr_stall_penalty_gain = 0.08
        self._vr_low_alt_target = 0.22
        self._vr_low_alt_penalty_gain = 0.06
        self._vr_mobility_grace_sec = 0.8
        self._ground_contact_armed = False
        self._ground_arm_height = 0.03
        self._airborne_steps = 0
        self._airborne_steps_to_arm = 2
        self._ground_touch_time_sec = 0.0
        self._ground_touch_timeout_sec = 0.5
        self._ground_touch_timeout_hit = False
        self.prev_action: np.ndarray | None = None
        self._pending_action_for_reward = np.zeros(4, dtype=np.float64)
        self._reward_episode_components: dict[str, float] = {
            k: 0.0 for k in VISION_REWARD_COMPONENT_KEYS
        }
        self._reward_last_step_components: dict[str, float] = {
            k: 0.0 for k in VISION_REWARD_COMPONENT_KEYS
        }

    ################################################################################

    def reset(self, seed=None, options=None):
        self._reset_vision_reward_diag()
        self._align_spawn_to_first_gate()
        return super().reset(seed=seed, options=options)

    def _align_spawn_to_first_gate(self) -> None:
        """Orient spawn so onboard camera faces the first target gate."""
        try:
            first_gate = np.asarray(self.racing_setup[0][0], dtype=np.float64)
        except Exception:
            return
        spawn = np.asarray(self.INIT_XYZS[0], dtype=np.float64)
        dxy = first_gate[:2] - spawn[:2]
        if float(np.linalg.norm(dxy)) < 1e-9:
            yaw = 0.0
        else:
            yaw = float(np.arctan2(dxy[1], dxy[0]))
        self.INIT_RPYS[0, :] = np.array([0.0, 0.0, yaw], dtype=np.float64)

    def step(self, action):
        self._pending_action_for_reward = np.asarray(action, dtype=np.float64).reshape(-1)
        obs, reward, terminated, truncated, info = super().step(action)
        if self.OBS_TYPE == ObservationType.RGB:
            self.prev_action = self._pending_action_for_reward.copy()
        if isinstance(info, dict) and (
            terminated or truncated
        ) and self.OBS_TYPE == ObservationType.RGB:
            gp = int(sum(self.passing_flag))
            ng = int(len(self.passing_flag))
            info["gates_passed"] = gp
            info["num_gates"] = ng
            info["completed"] = int(ng > 0 and gp >= ng)
            info["terminated"] = int(terminated)
            info["truncated"] = int(truncated)
            info["time_oob_trunc"] = int(truncated)
            totals = self.get_vision_reward_episode_totals()
            info["reward_components_episode"] = {
                k: float(totals.get(k, 0.0)) for k in VISION_REWARD_COMPONENT_KEYS
            }
            for k in VISION_REWARD_COMPONENT_KEYS:
                info[f"rew_sum_{k}"] = float(totals.get(k, 0.0))
        return obs, reward, terminated, truncated, info

    def _reset_vision_reward_diag(self) -> None:
        self.prev_action = None
        self._ground_contact_armed = False
        self._airborne_steps = 0
        self._ground_touch_time_sec = 0.0
        self._ground_touch_timeout_hit = False
        self._pending_action_for_reward = np.zeros(4, dtype=np.float64)
        self._reward_episode_components = {k: 0.0 for k in VISION_REWARD_COMPONENT_KEYS}
        self._reward_last_step_components = {k: 0.0 for k in VISION_REWARD_COMPONENT_KEYS}

    def _effective_ground_contact(self, state: np.ndarray, touching_ground_raw: bool) -> bool:
        """Ignore pad contact until the drone first lifts off from ground."""
        if self._ground_contact_armed:
            return bool(touching_ground_raw)
        if (not bool(touching_ground_raw)) and float(state[2]) >= float(self._ground_arm_height):
            self._airborne_steps += 1
        else:
            self._airborne_steps = 0
        if self._airborne_steps >= int(self._airborne_steps_to_arm):
            self._ground_contact_armed = True
            return bool(touching_ground_raw)
        return False

    def _update_ground_touch_timeout(self, touching_ground_raw: bool) -> bool:
        """Terminate if continuous ground contact lasts too long."""
        if touching_ground_raw:
            self._ground_touch_time_sec += float(self.CTRL_TIMESTEP)
        else:
            self._ground_touch_time_sec = 0.0
        self._ground_touch_timeout_hit = (
            self._ground_touch_time_sec >= float(self._ground_touch_timeout_sec)
        )
        return bool(self._ground_touch_timeout_hit)

    def _accumulate_vision_reward_components(self, comps: dict[str, float]) -> None:
        if self.OBS_TYPE != ObservationType.RGB:
            return
        self._reward_last_step_components = dict(comps)
        for k in VISION_REWARD_COMPONENT_KEYS:
            self._reward_episode_components[k] += float(comps.get(k, 0.0))

    def _empty_vision_components(self) -> dict[str, float]:
        return {k: 0.0 for k in VISION_REWARD_COMPONENT_KEYS}

    def _vision_dense_terms(
        self, state: np.ndarray, cur_dist: float, prev_dist: float
    ) -> tuple[float, float, float]:
        """Distance progress, velocity alignment, optional near-gate penalty."""
        dist_prog = self._vr_dist_scale * float(prev_dist - cur_dist)
        vel_al = 0.0
        near_pen = 0.0
        next_idx = None
        for i, key in enumerate(self.racing_setup.keys()):
            if not self.passing_flag[i]:
                next_idx = key
                break
        if next_idx is None:
            return dist_prog, vel_al, near_pen
        gate = np.array(self.racing_setup[next_idx][0], dtype=np.float64)
        pos = np.asarray(state[:3], dtype=np.float64)
        to_gate = gate - pos
        dist = float(np.linalg.norm(to_gate))
        if dist > 1e-6:
            dir_g = to_gate / dist
            vel = np.asarray(state[10:13], dtype=np.float64)
            align = float(np.dot(vel, dir_g))
            align_c = float(np.clip(align, -4.0, 4.0))
            if align_c >= 0.0:
                # Super-linear reward toward the gate to make forward commitment
                # clearly better than hovering.
                vel_al = self._vr_vel_align_gain * (align_c + 0.35 * align_c * align_c)
            else:
                # Stronger punishment for moving away from the target gate.
                vel_al = self._vr_vel_align_gain * (2.2 * align_c)
        if self._vr_near_gate_gain > 0.0 and dist > 1e-6:
            # Softer penalty when close to gate but not yet in the pass volume (axis gate).
            if dist < 2.5:
                near_pen = -self._vr_near_gate_gain * float(np.exp(-dist / 1.2))
        return dist_prog, vel_al, near_pen

    def _vision_anti_idle_terms(
        self, state: np.ndarray, elapsed_sec: float
    ) -> tuple[float, float]:
        """Penalize lingering low and near-stationary after initial takeoff grace."""
        if float(elapsed_sec) < float(self._vr_mobility_grace_sec):
            return 0.0, 0.0
        h_speed = float(np.linalg.norm(np.asarray(state[10:12], dtype=np.float64)))
        z = float(state[2])
        stall_pen = -self._vr_stall_penalty_gain * max(
            0.0, self._vr_stall_speed_thresh - h_speed
        )
        low_alt_pen = -self._vr_low_alt_penalty_gain * max(
            0.0, self._vr_low_alt_target - z
        )
        return stall_pen, low_alt_pen

    def _vision_terminal_reward_and_components(
        self,
        state: np.ndarray,
        *,
        passing: bool,
        passed_gate_index: int | None,
        cur_dist: float,
        prev_dist: float,
        collide: bool,
        ground: bool,
        elapsed_sec: float,
        episode_len_sec: float,
        num_gates: int,
    ) -> tuple[float, dict[str, float]]:
        if collide or ground:
            comps = self._empty_vision_components()
            comps["collision"] = -50.0
            return -50.0, comps

        comps = self._empty_vision_components()
        action = np.asarray(
            getattr(self, "_pending_action_for_reward", np.zeros(4)), dtype=np.float64
        ).reshape(-1)
        ang = state[13:16]
        omega_n = float(np.linalg.norm(ang))
        comps["ang_vel_penalty"] = -self._vr_angvel_penalty * omega_n
        wz_abs = float(abs(ang[2]))
        yaw_excess = max(0.0, wz_abs - self._vr_yaw_spin_rate_limit_rps)
        comps["yaw_spin_excess"] = -self._vr_yaw_spin_excess_gain * yaw_excess
        comps["time_penalty"] = float(self._vr_time_penalty)
        pa = self.prev_action
        if pa is not None and pa.shape == action.shape:
            comps["smoothness"] = -self._vr_smoothness_gain * float(
                np.linalg.norm(action - pa)
            )
        stall_pen, low_alt_pen = self._vision_anti_idle_terms(state, elapsed_sec)
        comps["stall_penalty"] = stall_pen
        comps["low_altitude"] = low_alt_pen

        if passing:
            gi = int(passed_gate_index if passed_gate_index is not None else 0)
            comps["gate_pass"] = self._vr_gate_pass_base + self._vr_gate_progressive * float(
                gi
            )
            all_done = all(self.passing_flag)
            if all_done and num_gates > 0:
                rem = max(0.0, float(episode_len_sec) - float(elapsed_sec))
                comps["completion"] = self._vr_completion_max * (
                    rem / max(float(episode_len_sec), 1e-6)
                )
            d_p, v_a, n_g = self._vision_dense_terms(state, cur_dist, prev_dist)
            comps["distance_progress"] = d_p
            comps["vel_alignment"] = v_a
            comps["near_gate"] = n_g
            total = float(sum(comps.values()))
            return total, comps

        d_p, v_a, n_g = self._vision_dense_terms(state, cur_dist, prev_dist)
        comps["distance_progress"] = d_p
        comps["vel_alignment"] = v_a
        comps["near_gate"] = n_g
        total = float(sum(comps.values()))
        return total, comps

    def get_vision_reward_episode_totals(self) -> dict[str, float]:
        """Episode sums of vision reward components (RGB mode)."""
        return dict(self._reward_episode_components)

    def get_vision_reward_last_step(self) -> dict[str, float]:
        return dict(self._reward_last_step_components)

    ################################################################################

    def _addObstacles(self):
        """Add obstacles to the environment.

        Extends the superclass method and add the gate build of cubes and an architrave.

        """
        super()._addObstacles()
        g1 = p.loadURDF(pkg_resources.resource_filename('gym_pybullet_drones', 'assets/gate.urdf'),
                   [0, 1, 0],
                   p.getQuaternionFromEuler([0, 0, np.pi/2]),
                   physicsClientId=self.CLIENT
                   )
        g2 = p.loadURDF(pkg_resources.resource_filename('gym_pybullet_drones', 'assets/gate.urdf'),
                   [0.5, 3, 0],
                   p.getQuaternionFromEuler([0, 0, np.pi/2]),
                   physicsClientId=self.CLIENT
                   )
        g3 = p.loadURDF(pkg_resources.resource_filename('gym_pybullet_drones', 'assets/gate.urdf'),
                   [-0.5, 5, 0],
                   p.getQuaternionFromEuler([0, 0, np.pi/2]),
                   physicsClientId=self.CLIENT
                   )
        g4 = p.loadURDF(pkg_resources.resource_filename('gym_pybullet_drones', 'assets/gate.urdf'),
                   [-0.5, 6, 0],
                   p.getQuaternionFromEuler([0, 0, np.pi/2]),
                   physicsClientId=self.CLIENT
                   )

        self.GATE_IDs = np.array([g1, g2, g3, g4])

    def _computeReward(self):
        """Computes the current reward value.

        Returns
        -------
        float
            The reward.

        """
        state = self._getDroneStateVector(0)
        ang_vel = state[13:16]
        next_key = 0
        cur_dist = 0.0
        prev_dist = 0.0
        for i, key in enumerate(self.racing_setup.keys()):
            if self.passing_flag[i]:
                continue
            next_key = key
            cur_dist = np.linalg.norm(np.array(self.racing_setup[key][0]) - state[:3])
            prev_dist = np.linalg.norm(np.array(self.racing_setup[key][0]) - self.prev_pos)
            break
        self.prev_pos = state[:3]
        wz = float(ang_vel[2])
        yaw_rate_pen = 0.012 * abs(wz) + 0.002 * (wz * wz)
        on_way_reward = prev_dist - cur_dist - 0.001 * np.linalg.norm(ang_vel) - yaw_rate_pen
        passing = False
        passed_gate_index: int | None = None
        for i, key in enumerate(self.racing_setup.keys()):
            if self.passing_flag[i]:
                continue
            if self.racing_setup[key][1][0] < state[0] < self.racing_setup[key][2][0] and \
                self.racing_setup[key][1][1] < state[1] < self.racing_setup[key][1][1] + 2*self.offset and \
                self.offset < state[2] < self.offset + self.h:
                passing = True
                passed_gate_index = int(i)
                self.passing_flag[i] = True
                break
        self.collide = False
        for i in range(4):
            contact_points = p.getContactPoints(bodyA=self.DRONE_IDS[0],
                       bodyB=self.GATE_IDs[i],
                       physicsClientId=self.CLIENT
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

        if self.OBS_TYPE == ObservationType.RGB:
            elapsed = self.step_counter / float(self.PYB_FREQ)
            num_gates = len(self.passing_flag)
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
                num_gates=num_gates,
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

        # Kinematic / privileged observation — legacy reward (unchanged).
        if passing:
            if self.verbose:
                print("passing")
                print(state[:3])
                print(self.passing_flag)
            completion_bonus = 1000 if all(self.passing_flag) else 0
            reward = 10 + completion_bonus
        elif self.collide:
            if self.verbose:
                print("collide")
                print(state[:3])
            reward = -50
        elif ground_event:
            reward = -50
        else:
            reward = on_way_reward

        return reward

    ################################################################################
    def _computeTruncated(self):
        """Computes the current truncated value.

        Returns
        -------
        bool
            Whether the current episode timed out.

        """
        state = self._getDroneStateVector(0)
        # Intentionally no roll/pitch (tilt) angle truncation — allow full attitude.
        if (abs(state[0]) > self.w/2 + 0.5 + 2*self.offset or state[1] > 6 or state[1] < -2 * self.offset \
        or state[3] > self.h + 2 * self.offset# Truncate when the drone is too far away
        ):
            if self.passing_flag[0] and self.verbose:
                print('trucated')
                print(state[:3])
            return True
        if self.step_counter/self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        else:
            return False

    def _computeTerminated(self):
        """Computes the current done value.

        Returns
        -------
        bool
            Whether the current episode is done.

        """
        # pass 3rd gate, hit a gate, or land on the ground
        if self.passing_flag[2] or self.collide or self.touching_ground or self._ground_touch_timeout_hit:
            return True
        return False

    ################################################################################

    def _computeInfo(self):
        """Computes the current info dict(s).

        Unused.

        Returns
        -------
        dict[str, int]
            Dummy value.

        """
        return {"answer": 42} #### Calculated by the Deep Thought supercomputer in 7.5M years

    ################################################################################

    def _clipAndNormalizeState(self,
                               state
                               ):
        """Normalizes a drone's state to the [-1,1] range.

        Parameters
        ----------
        state : ndarray
            (20,)-shaped array of floats containing the non-normalized state of a single drone.

        Returns
        -------
        ndarray
            (20,)-shaped array of floats containing the normalized state of a single drone.

        """
        MAX_LIN_VEL_XY = 3
        MAX_LIN_VEL_Z = 1

        MAX_XY = MAX_LIN_VEL_XY*self.EPISODE_LEN_SEC
        MAX_Z = MAX_LIN_VEL_Z*self.EPISODE_LEN_SEC

        MAX_PITCH_ROLL = np.pi # Full range

        clipped_pos_xy = np.clip(state[0:2], -MAX_XY, MAX_XY)
        clipped_pos_z = np.clip(state[2], 0, MAX_Z)
        clipped_rp = np.clip(state[7:9], -MAX_PITCH_ROLL, MAX_PITCH_ROLL)
        clipped_vel_xy = np.clip(state[10:12], -MAX_LIN_VEL_XY, MAX_LIN_VEL_XY)
        clipped_vel_z = np.clip(state[12], -MAX_LIN_VEL_Z, MAX_LIN_VEL_Z)

        if self.GUI:
            self._clipAndNormalizeStateWarning(state,
                                               clipped_pos_xy,
                                               clipped_pos_z,
                                               clipped_rp,
                                               clipped_vel_xy,
                                               clipped_vel_z
                                               )

        normalized_pos_xy = clipped_pos_xy / MAX_XY
        normalized_pos_z = clipped_pos_z / MAX_Z
        normalized_rp = clipped_rp / MAX_PITCH_ROLL
        normalized_y = state[9] / np.pi # No reason to clip
        normalized_vel_xy = clipped_vel_xy / MAX_LIN_VEL_XY
        normalized_vel_z = clipped_vel_z / MAX_LIN_VEL_XY
        normalized_ang_vel = state[13:16]/np.linalg.norm(state[13:16]) if np.linalg.norm(state[13:16]) != 0 else state[13:16]

        norm_and_clipped = np.hstack([normalized_pos_xy,
                                      normalized_pos_z,
                                      state[3:7],
                                      normalized_rp,
                                      normalized_y,
                                      normalized_vel_xy,
                                      normalized_vel_z,
                                      normalized_ang_vel,
                                      state[16:20]
                                      ]).reshape(20,)

        return norm_and_clipped

    ################################################################################

    def _clipAndNormalizeStateWarning(self,
                                      state,
                                      clipped_pos_xy,
                                      clipped_pos_z,
                                      clipped_rp,
                                      clipped_vel_xy,
                                      clipped_vel_z,
                                      ):
        """Debugging printouts associated to `_clipAndNormalizeState`.

        Print a warning if values in a state vector is out of the clipping range.

        """
        if not(clipped_pos_xy == np.array(state[0:2])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped xy position [{:.2f} {:.2f}]".format(state[0], state[1]))
        if not(clipped_pos_z == np.array(state[2])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped z position [{:.2f}]".format(state[2]))
        if not(clipped_rp == np.array(state[7:9])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped roll/pitch [{:.2f} {:.2f}]".format(state[7], state[8]))
        if not(clipped_vel_xy == np.array(state[10:12])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped xy velocity [{:.2f} {:.2f}]".format(state[10], state[11]))
        if not(clipped_vel_z == np.array(state[12])).all():
            print("[WARNING] it", self.step_counter, "in FlyThruGateAviary._clipAndNormalizeState(), clipped z velocity [{:.2f}]".format(state[12]))
