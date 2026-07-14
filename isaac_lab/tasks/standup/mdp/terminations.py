# HoST standup termination conditions.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def illegal_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Terminate if any non-foot body contacts the ground with force > threshold.

    In HoST Isaac Gym, this is:
        torch.any(torch.norm(contact_forces[:, termination_indices, :], dim=-1) > 1., dim=1)

    Note: The contact sensor data attribute may be `force_w` or `net_forces_w`
    depending on the Isaac Lab version.
    """
    contact_sensor = env.scene["contact_forces"]
    # Try common attribute names for contact force data
    if hasattr(contact_sensor.data, "net_forces_w"):
        forces = contact_sensor.data.net_forces_w
    elif hasattr(contact_sensor.data, "force_w"):
        forces = contact_sensor.data.force_w
    elif hasattr(contact_sensor.data, "force_matrix_w"):
        forces = contact_sensor.data.force_matrix_w
    else:
        # Fallback: try to get any available force tensor
        forces = contact_sensor.data.force_w  # will raise if truly unavailable

    # Select only the bodies specified in sensor_cfg
    body_forces = forces[:, sensor_cfg.body_ids, :]
    return torch.any(torch.norm(body_forces, dim=-1) > threshold, dim=1)


def dof_vel_violation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    vel_limit: float = 300.0,
) -> torch.Tensor:
    """Terminate if any joint velocity exceeds the limit (HoST-style).

    Original host_ground.py check_termination():
        (torch.abs(self.dof_vel.max(dim=1).values) > self.cfg.curriculum.dof_vel_limit)
    """
    asset: Articulation = env.scene[asset_cfg.name]
    max_vel = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids]).max(dim=1).values
    return max_vel > vel_limit


def base_vel_violation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    vel_limit: float = 20.0,
) -> torch.Tensor:
    """Terminate if base linear velocity exceeds limit.

    Original:
        torch.norm(self.base_lin_vel[:, :3], dim=-1) > self.cfg.curriculum.base_vel_limit
    """
    asset: Articulation = env.scene[asset_cfg.name]
    base_vel = torch.norm(asset.data.root_lin_vel_b[:, :3], dim=-1)
    return base_vel > vel_limit
