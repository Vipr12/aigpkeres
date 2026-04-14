"""
Adversarial curriculum outer loop: evaluate -> mine failures -> PPO finetune -> dynamics fit.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from aigp.dynamics_replay_buffer import DynamicsReplayBuffer
from curriculum.adversarial import AdversarialCurriculum
from gym_pybullet_drones.envs.FlyThruGateProcedural import FlyThruGateProcedural
from gym_pybullet_drones.utils.enums import ActionType, ObservationType
from ppo import PPO


def _ppo_train_chunk(
    env: FlyThruGateProcedural,
    ppo_agent: PPO,
    batch: list[dict],
    timesteps: int,
    replay: DynamicsReplayBuffer | None,
) -> None:
    state_dim, action_dim = 36, 4
    gamma = 0.99
    K_epochs = 40
    eps_clip = 0.2
    lr_actor = 0.0003
    lr_critic = 0.001
    action_std_decay_rate = 0.05
    min_action_std = 0.1
    action_std_decay_freq = int(2.5e5)
    update_timestep = max(256, int(env.EPISODE_LEN_SEC * env.CTRL_FREQ * 2))

    time_step = 0
    ep = 0
    while time_step < timesteps:
        meta = batch[ep % len(batch)]
        obs, _ = env.reset(options={"track": meta["track"]})
        done = False
        max_ep_steps = int(max(2000, env.EPISODE_LEN_SEC * env.CTRL_FREQ * 2))
        for _ in range(max_ep_steps):
            action = ppo_agent.select_action(obs)
            action = np.expand_dims(action, axis=0)
            obs_prev = np.array(obs, copy=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if replay is not None:
                replay.push(
                    obs_prev.reshape(-1),
                    action.reshape(-1),
                    np.asarray(obs).reshape(-1),
                    done,
                )
            ppo_agent.buffer.rewards.append(reward)
            ppo_agent.buffer.is_terminals.append(done)
            time_step += 1
            if time_step % update_timestep == 0:
                ppo_agent.update()
            if time_step % action_std_decay_freq == 0:
                ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)
            if time_step >= timesteps or done:
                break
        ep += 1
        if time_step >= timesteps:
            break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo-checkpoint", type=str, default="log_dir/racing2/final_ppo_drone.pth")
    ap.add_argument("--replay-path", type=str, default="log_dir/adversarial_replay.npz")
    ap.add_argument("--dynamics-buffer-epochs", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--eval-tracks", type=int, default=120)
    ap.add_argument("--ppo-steps-per-iter", type=int, default=8000)
    ap.add_argument("--difficulty", type=float, default=0.45)
    args = ap.parse_args()

    env = FlyThruGateProcedural(
        gui=False,
        obs=ObservationType.KIN,
        act=ActionType.RPM,
        difficulty=args.difficulty,
        dr_enabled=False,
    )
    ppo_agent = PPO(36, 4, 0.0003, 0.001, 0.99, 40, 0.2, 0.6)
    if os.path.isfile(args.ppo_checkpoint):
        ppo_agent.load(args.ppo_checkpoint)
        print("Loaded PPO:", args.ppo_checkpoint)
    else:
        print("Warning: no PPO checkpoint, training from scratch")

    replay = DynamicsReplayBuffer(36, 4, capacity=500_000)

    def evaluator(meta: dict) -> dict:
        obs, _ = env.reset(options={"track": meta["track"]})
        gates = 0
        completed = False
        max_ep_steps = int(max(1500, env.EPISODE_LEN_SEC * env.CTRL_FREQ * 2))
        for _ in range(max_ep_steps):
            a = ppo_agent.select_action(obs)
            obs, _, term, trunc, _ = env.step(np.expand_dims(a, axis=0))
            if term or trunc:
                gates = int(sum(env.passing_flag))
                completed = bool(env.passing_flag[-1]) if env.num_gates else False
                break
        else:
            gates = int(sum(env.passing_flag))
            completed = bool(env.passing_flag[-1]) if env.num_gates else False
        return {
            "gates_passed": gates,
            "completed": completed,
            "score": float(gates),
        }

    cur = AdversarialCurriculum(
        agent_evaluator=evaluator,
        num_eval_tracks=args.eval_tracks,
        failure_percentile=10,
        num_variations_per_failure=8,
        base_difficulty=args.difficulty,
    )

    for it in range(args.iterations):
        print(f"\n=== Adversarial iteration {it + 1}/{args.iterations} ===")
        summ = cur.run_iteration()
        print("Curriculum summary:", summ)
        batch = cur.get_training_distribution()
        print("Training batch size:", len(batch))
        _ppo_train_chunk(env, ppo_agent, batch, args.ppo_steps_per_iter, replay)
        out_ppo = _ROOT / "log_dir" / "adversarial_ppo_latest.pth"
        out_ppo.parent.mkdir(parents=True, exist_ok=True)
        ppo_agent.save(str(out_ppo))
        print("Saved PPO to", out_ppo)
        if len(replay) > 0:
            replay.save(args.replay_path)
            print("Saved replay", args.replay_path, "n=", len(replay))
            subprocess.run(
                [
                    sys.executable,
                    str(_ROOT / "train_dynamics.py"),
                    "--buffer",
                    args.replay_path,
                    "--epochs",
                    str(args.dynamics_buffer_epochs),
                ],
                check=False,
                cwd=str(_ROOT),
            )
        d_new = cur.maybe_raise_difficulty(float(summ["adversarial_fail_rate"]))
        env.difficulty = d_new
        print("log_stats", cur.log_stats(), "difficulty ->", d_new)

    env.close()


if __name__ == "__main__":
    main()
