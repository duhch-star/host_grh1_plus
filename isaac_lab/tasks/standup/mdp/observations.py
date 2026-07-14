# HoST standup observations — history-stacked observation configuration.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def history_stacked_standup(
    env: ManagerBasedRLEnv,
    history_length: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str | None = None,
    cycle_time: float = 0.5,
) -> torch.Tensor:
    """History-stacked observation for standup task.

    Mirrors HoST's compute_observations() logic:
      [base_ang_vel, projected_gravity, dof_pos, dof_vel, actions]

    No velocity commands are tracked (standup has no locomotion command).
    """
    from isaaclab.assets import Articulation

    asset: Articulation = env.scene[asset_cfg.name]

    # Per-step observation (no history yet)
    base_ang_vel = asset.data.root_ang_vel_b * 0.25          # scale = 0.25 (HoST)
    projected_gravity = asset.data.projected_gravity_b
    dof_pos = asset.data.joint_pos[:, asset_cfg.joint_ids] * 1.0   # scale = 1.0
    dof_vel = asset.data.joint_vel[:, asset_cfg.joint_ids] * 0.05  # scale = 0.05
    actions = env.action_manager.action

    single_obs = torch.cat(
        [base_ang_vel, projected_gravity, dof_pos, dof_vel, actions],
        dim=-1,
    )

    # History stacking: maintain a buffer of past observations
    obs_dim = single_obs.shape[-1]

    if not hasattr(env, "_standup_obs_history"):
        env._standup_obs_history = torch.zeros(
            env.num_envs, history_length, obs_dim, device=env.device
        )

    # Shift history and insert new observation
    env._standup_obs_history = torch.cat(
        [env._standup_obs_history[:, 1:], single_obs.unsqueeze(1)], dim=1
    )

    return env._standup_obs_history.flatten(1)  # (N, history_length * obs_dim)
