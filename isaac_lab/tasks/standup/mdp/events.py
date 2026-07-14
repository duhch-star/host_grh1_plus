# HoST standup events — pulling force + domain randomization.
#
# The key innovation from HoST: an upward pulling force applied to the
# base_link that gives the robot an initial "boost" to discover standup
# motions. The force is gradually reduced via curriculum as the robot
# learns to stand on its own.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class apply_lifting_force(ManagerTermBase):
    """Apply a Z-upward force to the robot's base link to assist standing-up.

    This is the Isaac Lab equivalent of HoST's `gym.apply_rigid_body_force_tensors()`.
    The force magnitude is read from ``env._lifting_force``, which is initialized
    from the config and progressively reduced by the curriculum.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        # Initialize env-level force if not already set by curriculum
        if not hasattr(env, "_lifting_force"):
            env._lifting_force = cfg.params.get("force", 60.0)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        force: float = 60.0,
    ):
        """Apply external force to the base link along +Z."""
        asset: Articulation = env.scene[asset_cfg.name]
        body_idx = asset_cfg.body_ids[0] if asset_cfg.body_ids is not None else 0

        # Read current force from env (updated by curriculum)
        current_force = getattr(env, "_lifting_force", force)

        # External force in world frame: +Z direction
        external_forces = torch.zeros(env.num_envs, asset.num_bodies, 3, device=env.device)
        external_forces[:, body_idx, 2] = current_force

        # Only apply if base is not too upright (orientation gate)
        # This mirrors HoST's check: projected_gravity[:, 2] < -0.8
        upright_gate = (
            asset.data.projected_gravity_b[:, 2] < -0.8
        ).float().unsqueeze(-1).unsqueeze(-1)
        external_forces = external_forces * upright_gate

        # Apply the force (world frame: +Z, zero torque)
        asset.set_external_force_and_torque(
            forces=external_forces,
            torques=torch.zeros_like(external_forces),
            env_ids=env_ids,
            is_global=True,
        )


class randomize_initial_joint_positions(ManagerTermBase):
    """Randomize joint positions at reset within a range around defaults.

    Equivalent to HoST's _reset_dofs() domain randomization.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        scale_range: tuple[float, float] = (0.9, 1.1),
        offset_range: tuple[float, float] = (-0.1, 0.1),
    ):
        """Randomly perturb joint positions around defaults."""
        asset: Articulation = env.scene[asset_cfg.name]
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)

        n = len(env_ids)
        joint_ids = asset_cfg.joint_ids

        # Random scale + offset
        scale = torch_rand_float(scale_range[0], scale_range[1], (n, len(joint_ids)), device=env.device)
        offset = torch_rand_float(offset_range[0], offset_range[1], (n, len(joint_ids)), device=env.device)

        default_pos = asset.data.default_joint_pos[:, joint_ids][env_ids]
        new_pos = default_pos * scale + offset

        # Clip to soft limits (if available)
        try:
            lower = asset.data.soft_joint_pos_limits[:, joint_ids, 0][env_ids]
            upper = asset.data.soft_joint_pos_limits[:, joint_ids, 1][env_ids]
        except AttributeError:
            lower = asset.data.joint_pos_limits[:, joint_ids, 0][env_ids]
            upper = asset.data.joint_pos_limits[:, joint_ids, 1][env_ids]
        new_pos = torch.clip(new_pos, lower, upper)

        zero_vel = torch.zeros_like(new_pos)
        asset.write_joint_state_to_sim(new_pos, zero_vel, joint_ids=joint_ids, env_ids=env_ids)


def torch_rand_float(lower: float, upper: float, shape: tuple, device: str) -> torch.Tensor:
    """Generate uniform random tensor in [lower, upper]."""
    return (upper - lower) * torch.rand(*shape, device=device) + lower


# ═══════════════════════════════════════════════════════════════════
# Curriculum — adjust lifting force based on head height
# ═══════════════════════════════════════════════════════════════════

class lifting_force_curriculum(ManagerTermBase):
    """Gradually reduce lifting force as the robot learns to stand.

    HoST original update_force_curriculum():
        if mean(head_height) > threshold:
            force = max(0, force - 20)

    The current force is stored in ``env._lifting_force``. On reset, if the
    mean base height of resetting environments exceeds the threshold, the
    force is reduced.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.threshold_height = cfg.params.get("threshold_height", 0.38)
        self.force_reduction = cfg.params.get("force_reduction", 20.0)
        self.min_force = cfg.params.get("min_force", 0.0)
        # Ensure env-level force storage exists
        if not hasattr(env, "_lifting_force"):
            env._lifting_force = cfg.params.get("force", 60.0)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        threshold_height: float = 0.38,
        force_reduction: float = 20.0,
        min_force: float = 0.0,
    ):
        """Reduce lifting force if mean base height exceeds threshold."""
        asset: Articulation = env.scene[asset_cfg.name]
        if env_ids is None or len(env_ids) == 0:
            return

        # Check base height of the resetting environments (absolute world Z)
        body_idx = asset_cfg.body_ids[0] if asset_cfg.body_ids is not None else 0
        base_z = asset.data.body_link_pos_w[env_ids, body_idx, 2]
        mean_height = base_z.mean().item()

        if mean_height > threshold_height:
            env._lifting_force = max(min_force, env._lifting_force - force_reduction)
