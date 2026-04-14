"""

Train PPO (Stable-Baselines3) on FlyThruGate with SubprocVecEnv — one shared model,

onboard RGB + simulated IMU only (MultiInputPolicy).

"""

from __future__ import annotations



import argparse

import os

import sys

from datetime import datetime

from pathlib import Path



# Limit BLAS threads before numpy/torch import when using SubprocVecEnv

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):

    os.environ.setdefault(k, "1")



import numpy as np

import torch

from stable_baselines3 import PPO

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from stable_baselines3.common.torch_layers import CombinedExtractor

from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor



_ROOT = Path(__file__).resolve().parent

if str(_ROOT) not in sys.path:

    sys.path.insert(0, str(_ROOT))



from aigp.racing_env_wrappers import (

    FlattenRacingAction,

    RacingEpisodicSeedWrapper,

    VisionImuDictWrapper,

)

from aigp.sb3_callbacks import (

    EpisodeStatsCsvCallback,

    PpoRewardLogCallback,

    WallTimeStopCallback,

)

from gym_pybullet_drones.envs.FlyThruGateAvitary import (

    FlyThruGateAvitary,

    VISION_REWARD_COMPONENT_KEYS,

)

from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural

from gym_pybullet_drones.utils.enums import ObservationType, ActionType





def _make_env_fn(

    rank: int,

    *,

    procedural: bool,

    difficulty: float,

    dr_enabled: bool,

    base_seed: int,

    gui: bool,

    gui_only_rank0: bool,

    imu_noise_std: float,

    vision_reward_kwargs: dict,

):

    """Picklable factory for SubprocVecEnv (must be top-level for spawn)."""



    def _init():

        use_gui = bool(gui) and (not gui_only_rank0 or rank == 0)

        obs_t = ObservationType.RGB

        act_t = ActionType.RPM

        if procedural:

            env = FlyThruGateProcedural(

                gui=use_gui,

                obs=obs_t,

                act=act_t,

                record=False,

                verbose=use_gui,

                difficulty=difficulty,

                dr_enabled=dr_enabled,

                **vision_reward_kwargs,

            )

        else:

            env = FlyThruGateAvitary(

                gui=use_gui,

                obs=obs_t,

                act=act_t,

                record=False,

                verbose=use_gui,

                **vision_reward_kwargs,

            )

        env = VisionImuDictWrapper(env, imu_noise_std=imu_noise_std)

        env = FlattenRacingAction(env)

        env = RacingEpisodicSeedWrapper(env, base_seed=base_seed, rank=rank)

        return env



    return _init





def train() -> None:

    ap = argparse.ArgumentParser(

        description="SB3 PPO on FlyThruGate — vision + IMU only (SubprocVecEnv)"

    )

    ap.add_argument("--timesteps", type=int, default=int(3e6), help="Total env steps")

    ap.add_argument(

        "--max-wall-seconds",

        type=float,

        default=None,

        help="Stop training after this many wall-clock seconds (use large --timesteps as cap)",

    )

    ap.add_argument("--gui", action="store_true", help="PyBullet GUI on worker rank 0 only")

    ap.add_argument("--save-every", type=int, default=100000, help="Checkpoint every N timesteps")

    ap.add_argument(

        "--target-reward",

        type=float,

        default=None,

        help="Stop when rollout mean reward reaches this (checked each rollout)",

    )

    ap.add_argument("--procedural", action="store_true", help="Procedural tracks")

    ap.add_argument("--difficulty", type=float, default=0.35)

    ap.add_argument("--dr", action="store_true", help="Domain randomization")

    ap.add_argument(

        "--imu-noise-std",

        type=float,

        default=0.0,

        help="Std dev of Gaussian noise on each IMU scalar",

    )

    ap.add_argument(

        "--vr-gate-pass-base",

        type=float,

        default=50.0,

        help="Vision reward: base per-gate pass bonus",

    )

    ap.add_argument(

        "--vr-gate-progressive",

        type=float,

        default=5.0,

        help="Vision reward: extra bonus per gate index on pass",

    )

    ap.add_argument(

        "--vr-completion-max",

        type=float,

        default=300.0,

        help="Vision reward: max completion bonus (scaled by remaining episode time)",

    )

    ap.add_argument(

        "--vr-time-penalty",

        type=float,

        default=-0.02,

        help="Vision reward: per-control-step time penalty (usually negative)",

    )

    ap.add_argument(

        "--vr-vel-align-gain",

        type=float,

        default=0.30,

        help="Vision reward: gain on velocity alignment toward next gate",

    )

    ap.add_argument(

        "--vr-dist-scale",

        type=float,

        default=2.5,

        help="Vision reward: scale on distance progress (prev_dist - cur_dist)",

    )

    ap.add_argument(

        "--vr-smoothness-gain",

        type=float,

        default=0.008,

        help="Vision reward: penalty gain on ||a_t - a_{t-1}||",

    )

    ap.add_argument("--run-name", type=str, default="racing2")

    ap.add_argument("--seed", type=int, default=42, help="Base seed (per-env: seed+rank offset)")

    ap.add_argument("--viz-every", type=int, default=0)

    ap.add_argument(

        "--viz-dynamics-ckpt",

        type=str,

        default="log_dir/dynamics_ckpt/gru_dynamics_best.pt",

    )

    ap.add_argument("--viz-out-dir", type=str, default="log_dir/mppi_viz")

    ap.add_argument("--num-envs", type=int, default=4)

    ap.add_argument("--n-steps", type=int, default=2048, help="Rollout length per env")

    ap.add_argument("--batch-size", type=int, default=64)

    ap.add_argument("--learning-rate", type=float, default=3e-4)

    ap.add_argument("--device", type=str, default="auto", help="cuda / cpu / auto")

    ap.add_argument("--n-epochs", type=int, default=10)

    ap.add_argument("--gamma", type=float, default=0.99)

    ap.add_argument("--gae-lambda", type=float, default=0.95)

    ap.add_argument("--clip-range", type=float, default=0.2)

    ap.add_argument("--ent-coef", type=float, default=0.0)

    ap.add_argument("--vf-coef", type=float, default=0.5)

    ap.add_argument("--max-grad-norm", type=float, default=0.5)

    ap.add_argument(

        "--tensorboard",

        action="store_true",

        help="Log to run_dir/tb (requires tensorboard package)",

    )

    args = ap.parse_args()



    log_dir = Path("log_dir")

    run_num = args.run_name.strip("/\\")

    run_dir = log_dir / run_num

    run_dir.mkdir(parents=True, exist_ok=True)

    # So live_training_dashboard.py --runs-mode active tracks this SB3 run.

    (log_dir / "dashboard_active_run.txt").write_text(run_num + "\n", encoding="utf-8")



    log_f_path = run_dir / "PPO_log.csv"

    episode_stats_path = run_dir / "episode_stats.csv"

    log_f = open(log_f_path, "w+", encoding="utf-8")

    ep_f = open(episode_stats_path, "w+", encoding="utf-8")

    log_f.write("episode,timestep,reward\n")

    rew_cols = ",".join(f"rew_sum_{k}" for k in VISION_REWARD_COMPONENT_KEYS)

    ep_f.write(

        "episode,timestep,episode_reward,gates_passed,num_gates,completed,terminated,"

        f"time_oob_trunc,{rew_cols}\n"

    )



    vision_reward_kwargs = {

        "vr_gate_pass_base": float(args.vr_gate_pass_base),

        "vr_gate_progressive": float(args.vr_gate_progressive),

        "vr_completion_max": float(args.vr_completion_max),

        "vr_time_penalty": float(args.vr_time_penalty),

        "vr_vel_align_gain": float(args.vr_vel_align_gain),

        "vr_dist_scale": float(args.vr_dist_scale),

        "vr_smoothness_gain": float(args.vr_smoothness_gain),

    }



    n_envs = max(1, int(args.num_envs))

    env_fns = [

        _make_env_fn(

            rank=i,

            procedural=args.procedural,

            difficulty=args.difficulty,

            dr_enabled=args.dr,

            base_seed=args.seed,

            gui=args.gui,

            gui_only_rank0=True,

            imu_noise_std=float(args.imu_noise_std),

            vision_reward_kwargs=vision_reward_kwargs,

        )

        for i in range(n_envs)

    ]



    vec_env = SubprocVecEnv(env_fns)

    vec_env = VecMonitor(vec_env, filename=str(run_dir / "vec_monitor"))



    policy_kwargs = dict(

        features_extractor_class=CombinedExtractor,

        features_extractor_kwargs=dict(

            cnn_output_dim=256,

            normalized_image=False,

        ),

        net_arch=dict(pi=[64, 64], vf=[64, 64]),

        activation_fn=torch.nn.Tanh,

    )



    device = args.device

    if device == "auto":

        device = "cuda" if torch.cuda.is_available() else "cpu"



    model = PPO(

        "MultiInputPolicy",

        vec_env,

        learning_rate=args.learning_rate,

        n_steps=args.n_steps,

        batch_size=args.batch_size,

        n_epochs=args.n_epochs,

        gamma=args.gamma,

        gae_lambda=args.gae_lambda,

        clip_range=args.clip_range,

        ent_coef=args.ent_coef,

        vf_coef=args.vf_coef,

        max_grad_norm=args.max_grad_norm,

        policy_kwargs=policy_kwargs,

        verbose=1,

        device=device,

        seed=args.seed,

        tensorboard_log=(str(run_dir / "tb") if args.tensorboard else None),

    )



    # Approximate old train_racing log frequency (10 * episode length in steps)

    ctrl_freq = 30

    ep_len_sec = 15.0

    log_freq = int(ep_len_sec * ctrl_freq * 10)



    cb_list = [

        CheckpointCallback(

            save_freq=max(1, int(args.save_every)),

            save_path=str(run_dir),

            name_prefix="sb3_ppo",

            verbose=1,

        ),

        EpisodeStatsCsvCallback(ep_f),

        PpoRewardLogCallback(log_f, log_every_steps=log_freq),

    ]

    if args.viz_every > 0:

        print(

            "Skipping MPPI visualization export: vision+IMU policies use MultiInputPolicy "

            "(no kin MLP export in this stack)."

        )



    if args.max_wall_seconds is not None and args.max_wall_seconds > 0:

        cb_list.append(WallTimeStopCallback(args.max_wall_seconds, verbose=1))



    if args.target_reward is not None:

        from stable_baselines3.common.callbacks import BaseCallback



        class StopOnMeanEpRewardCallback(BaseCallback):

            """Stop when rolling mean of recent episode returns reaches threshold."""



            def __init__(self, threshold: float, window: int = 50):

                super().__init__(0)

                self.threshold = float(threshold)

                self.window = int(window)



            def _on_step(self) -> bool:

                buf = getattr(self.model, "ep_info_buffer", None)

                if buf is None or len(buf) < 1:

                    return True

                recent = list(buf)[-self.window :]

                r = float(np.mean([float(x["r"]) for x in recent]))

                if r >= self.threshold:

                    print(

                        f"Target reward reached: mean episode return {r:.2f} >= {self.threshold}. Stopping."

                    )

                    return False

                return True



        cb_list.append(StopOnMeanEpRewardCallback(args.target_reward))



    callbacks = CallbackList(cb_list)



    start_time = datetime.now().replace(microsecond=0)

    print("Started training at (GMT):", start_time)

    print(

        f"device={device} | n_envs={n_envs} | n_steps={args.n_steps} | "

        f"obs=vision+imu | run_dir={run_dir}"

    )



    try:

        model.learn(

            total_timesteps=int(args.timesteps),

            callback=callbacks,

            progress_bar=True,

        )

    finally:

        log_f.close()

        ep_f.close()

        vec_env.close()



    final_zip = run_dir / "sb3_flythru_final.zip"

    model.save(str(final_zip))

    print("Saved SB3 model:", final_zip)

    print(

        "MPPI ActorCritic .pth export is not used for vision+IMU (MultiInputPolicy); "

        "SB3 checkpoint is the deliverable."

    )



    end_time = datetime.now().replace(microsecond=0)

    print("Finished training at (GMT):", end_time)

    print("Total training time:", end_time - start_time)





if __name__ == "__main__":

    train()


