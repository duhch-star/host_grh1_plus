#!/usr/bin/env python
"""HoST standup training entry point for GRH1-PULS on Isaac Lab.

Usage:
    cd /workspace/HoST
    export PYTHONPATH=/workspace/HoST:$PYTHONPATH
    python isaac_lab/scripts/train_standup.py

This script follows the standard Isaac Lab training pattern:
  1. Parse CLI args (--task, --headless, etc.)
  2. Launch the Isaac Sim app
  3. Create the environment and PPO runner
  4. Train
"""

import argparse
import os
import sys

# Ensure HoST root and isaaclab_rl are on the path
HOST_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HOST_ROOT not in sys.path:
    sys.path.insert(0, HOST_ROOT)
# isaaclab_rl provides RslRlVecEnvWrapper
ISAACLAB_RL = "/isaaclab/source/isaaclab_rl"
if ISAACLAB_RL not in sys.path:
    sys.path.insert(0, ISAACLAB_RL)

from isaaclab.app import AppLauncher

# ── CLI ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train GRH1-PULS standup policy.")
parser.add_argument("--task", type=str, default="grh1_puls_standup_flat",
                    help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None,
                    help="Number of environments to spawn.")
parser.add_argument("--seed", type=int, default=1,
                    help="Random seed.")
parser.add_argument("--max_iterations", type=int, default=None,
                    help="Override max training iterations.")

# Append Isaac Sim / AppLauncher args (provides --headless automatically)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# ── Launch Isaac Sim ─────────────────────────────────────────────
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

from isaac_lab.tasks.standup.config.grh1_puls.flat_env_cfg import GRH1PulsStandupFlatEnvCfg


def main():
    """Create environment and run PPO training."""
    env_cfg = GRH1PulsStandupFlatEnvCfg()
    env_cfg.seed = args_cli.seed

    if args_cli.num_envs is not None:
        env_cfg.num_envs = args_cli.num_envs

    # Create environment (no render_mode in headless — GLFW not available)
    env = ManagerBasedRLEnv(cfg=env_cfg)

    # Wrap for RSL-RL compatibility (ManagerBasedRLEnv → VecEnv)
    env = RslRlVecEnvWrapper(env)

    # PPO runner (using rsl_rl from pip — rsl-rl-lib >= 3.0.1)
    # Train config structure must match RslRlOnPolicyRunnerCfg.to_dict():
    #   runner-level keys at TOP LEVEL, policy/algorithm nested.
    max_iters = args_cli.max_iterations or 12000
    log_dir = os.path.join(HOST_ROOT, "logs", "rsl_rl", "grh1_puls_standup")
    train_cfg = {
        # ── Runner-level (flat, not nested under "runner") ──────
        "seed": args_cli.seed,
        "num_steps_per_env": 24,
        "max_iterations": max_iters,
        "save_interval": 500,
        "experiment_name": "grh1_puls_standup",
        "run_name": "",
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        # ── Policy network ──────────────────────────────────────
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.8,
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256],
            "activation": "elu",
            "actor_obs_normalization": False,
            "critic_obs_normalization": False,
        },
        # ── PPO Algorithm ───────────────────────────────────────
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }
    runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=env.device)

    print(f"Starting training: {max_iters} iterations")
    print(f"Logs: {log_dir}")

    runner.learn(
        num_learning_iterations=max_iters,
        init_at_random_ep_len=True,
    )

    simulation_app.close()


if __name__ == "__main__":
    main()
