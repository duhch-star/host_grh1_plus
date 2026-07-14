# HoST standup rewards — ported from Isaac Gym to Isaac Lab function style.
#
# Original source: HoST/legged_gym/legged_gym/envs/base/host_ground.py
# Each reward is an independent function taking (env, asset_cfg, ...) and
# returning a (num_envs,) tensor.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import numpy as np

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

# tolerance() is not available in all Isaac Lab versions — implement locally
def tolerance(x, lower, upper, margin, sigmas):
    """Gaussian tolerance function (from HoST / legged_gym).

    Returns a value in [0, 1] that is:
      - 1.0 when x is within [lower, upper]
      - decays toward 0 as x moves outside the bounds

    Args:
        x: Input tensor.
        lower: Lower bound (or None/-inf for no lower bound).
        upper: Upper bound (or None/inf for no upper bound).
        margin: Margin added to bounds for the Gaussian decay region.
        sigmas: Standard deviation of the Gaussian decay.
    """
    val = torch.zeros_like(x)
    if lower is not None and lower > float("-inf"):
        val = torch.max(val, lower - x)
    if upper is not None and upper < float("inf"):
        val = torch.max(val, x - upper)
    val = val.clamp(min=0.0)
    return torch.exp(-0.5 * (val / (margin * sigmas)) ** 2)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ── Helper ───────────────────────────────────────────────────────

def _get_body_pos_z(
    env: ManagerBasedRLEnv, asset: Articulation, body_name_or_pattern: str, aggregate: str = "mean"
) -> torch.Tensor:
    """Get the Z coordinate of one or more bodies in world frame.

    Args:
        env: The environment instance.
        asset: The articulation asset.
        body_name_or_pattern: Exact body name or regex pattern to match.
        aggregate: "mean" (average across matched bodies), "first", or "all".

    Returns:
        Tensor of shape (num_envs,) or (num_envs, num_bodies) depending on aggregate.
    """
    # find_bodies returns (indices_list, names_list) — list of ints
    indices = asset.find_bodies(body_name_or_pattern)[0]
    z_vals = asset.data.body_link_pos_w[:, indices, 2]  # (N, num_matched)
    if aggregate == "mean":
        return z_vals.mean(dim=-1)  # (N,)
    elif aggregate == "first":
        return z_vals[:, 0]  # (N,)
    else:
        return z_vals  # (N, num_matched)


# ═══════════════════════════════════════════════════════════════════
# Task rewards (product form — each multiplied into a running product)
# ═══════════════════════════════════════════════════════════════════

def orientation_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.99,
) -> torch.Tensor:
    """Reward body orientation: tolerance(-proj_gravity_z, [threshold, inf]).

    Original: _reward_orientation in host_ground.py
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return tolerance(
        -asset.data.projected_gravity_b[:, 2],
        lower=threshold,
        upper=float("inf"),
        margin=1.0,
        sigmas=0.05,
    )


def head_height_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    head_body_name: str = "torsor_link",
    foot_body_pattern: str = ".*_feet_link",
    target_height: float = 0.52,
) -> torch.Tensor:
    """Reward head (torso) height above feet.

    Original: _reward_head_height in host_ground.py
    """
    asset: Articulation = env.scene[asset_cfg.name]
    head_z = _get_body_pos_z(env, asset, head_body_name, "first")
    feet_z = _get_body_pos_z(env, asset, foot_body_pattern, "mean")
    return tolerance(
        (head_z - feet_z).unsqueeze(-1),
        lower=target_height,
        upper=float("inf"),
        margin=target_height,
        sigmas=0.1,
    ).squeeze(-1)


def task_product_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    orientation_threshold: float = 0.99,
    head_body_name: str = "torsor_link",
    foot_body_pattern: str = ".*_feet_link",
    target_head_height: float = 0.52,
) -> torch.Tensor:
    """Combined task reward using HoST's Gaussian product form.

    This is THE key innovation of HoST: task rewards are MULTIPLIED,
    not summed. This forces the policy to satisfy ALL task objectives
    simultaneously — you can't compensate for being on your back by
    having a high head height.

    Original HoST compute_reward():
        task_reward = 1.0
        task_reward *= orientation_reward()   # [0, 1]
        task_reward *= head_height_reward()    # [0, 1]
        total = w_task * task_reward + w_regu * sum(regu_terms) + ...

    Returns:
        Tensor (num_envs,) — product of orientation × head_height.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    # ── Orientation: tolerance(-proj_gravity_z, [threshold, inf]) ──
    ori = tolerance(
        -asset.data.projected_gravity_b[:, 2],
        lower=orientation_threshold,
        upper=float("inf"),
        margin=1.0,
        sigmas=0.05,
    )

    # ── Head height: tolerance(head_z - feet_z, [target, inf]) ──
    head_z = _get_body_pos_z(env, asset, head_body_name, "first")
    feet_z = _get_body_pos_z(env, asset, foot_body_pattern, "mean")
    hh = tolerance(
        (head_z - feet_z).unsqueeze(-1),
        lower=target_head_height,
        upper=float("inf"),
        margin=target_head_height,
        sigmas=0.1,
    ).squeeze(-1)

    # ── Product form ──
    return ori * hh


# ═══════════════════════════════════════════════════════════════════
# Regularization rewards (additive penalties, negative → 0 is best)
# ═══════════════════════════════════════════════════════════════════

def dof_acc_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint accelerations (L2 norm).

    Original: _reward_dof_acc
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # Use persistent buffer to compute acceleration (last_joint_vel may not exist)
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    if not hasattr(env, "_standup_last_joint_vel"):
        env._standup_last_joint_vel = torch.zeros_like(joint_vel)
    acc = (joint_vel - env._standup_last_joint_vel) / env.step_dt
    env._standup_last_joint_vel = joint_vel.clone()
    return torch.sum(torch.square(acc), dim=1)


def action_rate_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize change rate of actions.

    Original: _reward_action_rate
    """
    # env.action_manager.prev_action may not exist; maintain internal buffer
    curr_action = env.action_manager.action
    if not hasattr(env, "_standup_last_action"):
        env._standup_last_action = torch.zeros_like(curr_action)
    penalty = torch.sum(torch.square(curr_action - env._standup_last_action), dim=1)
    env._standup_last_action = curr_action.clone()
    return penalty


def smoothness_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Second-order action smoothness penalty.

    Original: _reward_smoothness
    """
    a_curr = env.action_manager.action
    # Maintain 2-step action history via persistent buffers
    if not hasattr(env, "_smoothness_prev1"):
        env._smoothness_prev1 = torch.zeros_like(a_curr)
        env._smoothness_prev2 = torch.zeros_like(a_curr)
    a_prev1 = env._smoothness_prev1
    a_prev2 = env._smoothness_prev2
    penalty = torch.sum(torch.square(a_curr - 2.0 * a_prev1 + a_prev2), dim=1)
    # Shift history
    env._smoothness_prev2 = a_prev1.clone()
    env._smoothness_prev1 = a_curr.clone()
    return penalty


def torques_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize applied joint torques (L2 norm).

    Original: _reward_torques
    """
    asset: Articulation = env.scene[asset_cfg.name]
    try:
        torque = asset.data.applied_torque[:, asset_cfg.joint_ids]
    except AttributeError:
        try:
            torque = asset.data.joint_torque[:, asset_cfg.joint_ids]
        except AttributeError:
            return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(torch.square(torque), dim=1)


def joint_power_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize high joint power = |torque * velocity|.

    Original: _reward_joint_power
    """
    asset: Articulation = env.scene[asset_cfg.name]
    try:
        torque = asset.data.applied_torque[:, asset_cfg.joint_ids]
    except AttributeError:
        try:
            torque = asset.data.joint_torque[:, asset_cfg.joint_ids]
        except AttributeError:
            return torch.zeros(env.num_envs, device=env.device)
    power = torch.abs(torque) * torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    return torch.sum(power, dim=1)


def dof_vel_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint velocities (L2 norm).

    Original: _reward_dof_vel
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def dof_pos_limits_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint positions exceeding soft limits (90% of URDF limits).

    Original: _reward_dof_pos_limits

    Note: `soft_joint_pos_limits` attribute name may vary across Isaac Lab versions.
    Falls back to `joint_pos_limits` if unavailable.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # Resolve limits — soft limits are absolute joint coordinates (same frame as joint_pos)
    try:
        limits = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]  # (N, J, 2) — absolute
    except AttributeError:
        limits = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]       # fallback to hard limits
    soft_lower = limits[..., 0]  # (N, J)
    soft_upper = limits[..., 1]  # (N, J)
    dof_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]  # absolute positions
    # Penalize when dof_pos exceeds [soft_lower, soft_upper]
    out_of_limit = -torch.clip(dof_pos - soft_lower, max=0.0)
    out_of_limit += torch.clip(dof_pos - soft_upper, min=0.0)
    return torch.sum(out_of_limit, dim=1)


def dof_vel_limits_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_vel_limit_factor: float = 0.9,
) -> torch.Tensor:
    """Penalize joint velocities close to the limit.

    Original: _reward_dof_vel_limits

    Note: `soft_joint_vel_limits` may be named differently; falls back to hard limits.
    Disabled (returns zero) if no limit info is available.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    try:
        vel_limits = asset.data.soft_joint_vel_limits[:, asset_cfg.joint_ids]
    except AttributeError:
        try:
            vel_limits = asset.data.joint_vel_limits[:, asset_cfg.joint_ids]
        except AttributeError:
            # No velocity limit info — skip this penalty
            return torch.zeros(env.num_envs, device=env.device)
    vel_limit = vel_limits * soft_vel_limit_factor
    return torch.sum(
        (torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids]) - vel_limit).clip(min=0.0, max=1.0),
        dim=1,
    )


def torque_limits_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_torque_limit: float = 0.9,
) -> torch.Tensor:
    """Penalize torques close to the limit.

    Original: _reward_torque_limits

    Note: Torque data attribute may be `applied_torque` or `joint_torque`;
    limit data may be `soft_joint_torque_limits` or `joint_torque_limits`.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # Get torque — try multiple attribute names
    try:
        torque = asset.data.applied_torque[:, asset_cfg.joint_ids]
    except AttributeError:
        try:
            torque = asset.data.joint_torque[:, asset_cfg.joint_ids]
        except AttributeError:
            return torch.zeros(env.num_envs, device=env.device)
    # Get torque limits
    try:
        torque_limits_vals = asset.data.soft_joint_torque_limits[:, asset_cfg.joint_ids]
    except AttributeError:
        try:
            torque_limits_vals = asset.data.joint_torque_limits[:, asset_cfg.joint_ids]
        except AttributeError:
            return torch.zeros(env.num_envs, device=env.device)
    limit = torque_limits_vals * soft_torque_limit
    return torch.sum(
        (torch.abs(torque) - limit).clip(min=0.0),
        dim=1,
    )


def joint_tracking_error_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize PD tracking error: target_pos - actual_pos.

    Original: _reward_joint_tracking_error

    Note: joint_pos_target may not be directly available; falls back to
    computing from the action and current position.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    try:
        target = asset.data.joint_pos_target[:, asset_cfg.joint_ids]
    except AttributeError:
        # Fallback: assume target = current_pos + scaled_action
        action = env.action_manager.action[:, asset_cfg.joint_ids]
        target = asset.data.joint_pos[:, asset_cfg.joint_ids] + action
    error = target - asset.data.joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(error), dim=1)


# ═══════════════════════════════════════════════════════════════════
# Style rewards (constrain motion style, mostly penalties)
# ═══════════════════════════════════════════════════════════════════

def waist_deviation_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    torsor_joint: str = "torsor_joint",
    limit: float = 1.4,
) -> torch.Tensor:
    """Penalize torso/waist joint exceeding limit.

    Original: _reward_waist_deviation
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_id = asset.find_joints(torsor_joint)[0][0]
    dof_pos = asset.data.joint_pos[:, joint_id]
    return (torch.abs(dof_pos) > limit).float()


def hip_yaw_deviation_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_pattern: str = ".*_leg_yaw_joint",
    limit_high: float = 1.4,
    limit_low: float = 0.9,
) -> torch.Tensor:
    """Penalize hip yaw joints deviating too far.

    Original G1: _reward_hip_yaw_deviation — checks max(|yaw|) > 1.4 OR min(|yaw|) > 0.9.
    Adapted for GRH1-PULS leg_yaw joints using the same two-threshold logic.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    idxs = asset.find_joints(joint_pattern)[0]
    dof_pos = torch.abs(asset.data.joint_pos[:, idxs])       # (N, 2)
    max_val = torch.max(dof_pos, dim=-1)[0]
    min_val = torch.min(dof_pos, dim=-1)[0]
    return ((max_val > limit_high) | (min_val > limit_low)).float()


def hip_roll_deviation_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_pattern: str = ".*_leg_roll_joint",
    limit_high: float = 1.4,
    limit_low: float = 0.9,
) -> torch.Tensor:
    """Penalize hip roll joints exceeding limits.

    Original: _reward_hip_roll_deviation
    """
    asset: Articulation = env.scene[asset_cfg.name]
    idxs = asset.find_joints(joint_pattern)[0]
    dof_pos = torch.abs(asset.data.joint_pos[:, idxs])
    max_val = torch.max(dof_pos, dim=-1)[0]
    min_val = torch.min(dof_pos, dim=-1)[0]
    return ((max_val > limit_high) | (min_val > limit_low)).float()


def hip_pitch_deviation_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_pattern: str = ".*_leg_pitch_joint",
    limit_high: float = 1.4,
    limit_low: float = 0.9,
) -> torch.Tensor:
    """Penalize hip pitch joints exceeding limits (GRH1-PULS specific).

    Added for GRH1-PULS: leg_pitch is the primary hip DOF (unlike G1 where hip_pitch is 3rd).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    idxs = asset.find_joints(joint_pattern)[0]
    dof_pos = torch.abs(asset.data.joint_pos[:, idxs])
    max_val = torch.max(dof_pos, dim=-1)[0]
    min_val = torch.min(dof_pos, dim=-1)[0]
    return ((max_val > limit_high) | (min_val > limit_low)).float()


def knee_deviation_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_pattern: str = ".*_knee_joint",
    limit_high: float = 2.85,
    limit_low: float = -0.06,
) -> torch.Tensor:
    """Penalize knee joints out of safe range.

    Original: _reward_knee_deviation
    """
    asset: Articulation = env.scene[asset_cfg.name]
    idxs = asset.find_joints(joint_pattern)[0]
    dof_pos = asset.data.joint_pos[:, idxs]
    return ((torch.max(dof_pos, dim=-1)[0] > limit_high) | (torch.min(dof_pos, dim=-1)[0] < limit_low)).float()


def shoulder_roll_deviation_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    left_joint: str = "left_arm_roll_joint",
    right_joint: str = "right_arm_roll_joint",
) -> torch.Tensor:
    """Penalize asymmetric shoulder roll.

    Original: _reward_shoulder_roll_deviation
    """
    asset: Articulation = env.scene[asset_cfg.name]
    left_id = asset.find_joints(left_joint)[0][0]
    right_id = asset.find_joints(right_joint)[0][0]
    return ((asset.data.joint_pos[:, left_id] < -0.02) | (asset.data.joint_pos[:, right_id] > 0.02)).float()


def shank_orientation_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    left_knee_name: str = "left_knee_link",
    right_knee_name: str = "right_knee_link",
    left_foot_name: str = "left_feet_link",
    right_foot_name: str = "right_feet_link",
    base_height_threshold: float = 0.18,
) -> torch.Tensor:
    """Reward shank (knee→foot) being close to vertical.

    Original: _reward_shank_orientation
    """
    asset: Articulation = env.scene[asset_cfg.name]

    left_knee_id = asset.find_bodies(left_knee_name)[0][0]
    right_knee_id = asset.find_bodies(right_knee_name)[0][0]
    left_foot_id = asset.find_bodies(left_foot_name)[0][0]
    right_foot_id = asset.find_bodies(right_foot_name)[0][0]

    left_knee = asset.data.body_link_pos_w[:, left_knee_id, :3]
    right_knee = asset.data.body_link_pos_w[:, right_knee_id, :3]
    left_foot = asset.data.body_link_pos_w[:, left_foot_id, :3]
    right_foot = asset.data.body_link_pos_w[:, right_foot_id, :3]

    left_vec = left_knee - left_foot   # (N, 3)
    right_vec = right_knee - right_foot

    left_ori = left_vec[:, 2] / (torch.norm(left_vec, dim=-1) + 1e-8)
    right_ori = right_vec[:, 2] / (torch.norm(right_vec, dim=-1) + 1e-8)
    feet_ori = (left_ori + right_ori) / 2.0

    base_height = asset.data.root_pos_w[:, 2] > base_height_threshold
    reward = tolerance(feet_ori, lower=0.8, upper=float("inf"), margin=1.0, sigmas=0.1)
    return reward * base_height.float()


def ground_parallel_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    left_foot_name: str = "left_feet_link",
    right_foot_name: str = "right_feet_link",
) -> torch.Tensor:
    """Reward foot being parallel to ground (ankle keypoints at same height).

    Original: _reward_ground_parallel
    """
    asset: Articulation = env.scene[asset_cfg.name]
    left_id = asset.find_bodies(left_foot_name)[0][0]
    right_id = asset.find_bodies(right_foot_name)[0][0]

    left_z = asset.data.body_link_pos_w[:, left_id, 2]
    right_z = asset.data.body_link_pos_w[:, right_id, 2]

    # Variance of the two foot heights should be low
    stacked = torch.stack([left_z, right_z], dim=-1)  # (N, 2)
    var = stacked.var(dim=-1)                          # (N,)
    return (var < 0.05).float()


def feet_distance_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    left_foot_name: str = "left_feet_link",
    right_foot_name: str = "right_feet_link",
) -> torch.Tensor:
    """Penalize feet being too far apart (> 0.4m between ankles).

    Original: _reward_feet_distance (note: original returns penalty > 0.9m)
    """
    asset: Articulation = env.scene[asset_cfg.name]
    left_id = asset.find_bodies(left_foot_name)[0][0]
    right_id = asset.find_bodies(right_foot_name)[0][0]

    left_pos = asset.data.body_link_pos_w[:, left_id, :3]
    right_pos = asset.data.body_link_pos_w[:, right_id, :3]
    dist = torch.norm(left_pos - right_pos, dim=-1)
    return (dist > 0.4).float()


def foot_displacement_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    foot_name: str = "left_feet_link",
    base_name: str = "base_link",
    height_threshold: float = 0.05,
    standup_height: float = 0.31,
) -> torch.Tensor:
    """Reward foot staying close to where it first touched the ground during standup.

    Original: _reward_left_foot_displacement / _reward_right_foot_displacement.
    Simplified: use a single function, apply symmetrically.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    foot_id = asset.find_bodies(foot_name)[0][0]
    base_id = asset.find_bodies(base_name)[0][0]

    base_xy = asset.data.body_link_pos_w[:, base_id, :2]
    foot_xy = asset.data.body_link_pos_w[:, foot_id, :2]
    foot_z = asset.data.body_link_pos_w[:, foot_id, 2]

    mse = torch.sum(torch.square(base_xy - foot_xy), dim=-1).clamp(min=0.3)
    reward = torch.exp(mse * -2.0)      # sigma = -2 matches HoST config
    grounded = (foot_z < 0.3).float()
    standup = (asset.data.root_pos_w[:, 2] > standup_height).float()
    return reward * grounded * standup


def style_ang_vel_xy_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    base_height_threshold: float = 0.18,
) -> torch.Tensor:
    """Reward low angular velocity XY when base is above phase1 height.

    Original: _reward_style_ang_vel_xy
    """
    asset: Articulation = env.scene[asset_cfg.name]
    base_height = asset.data.root_pos_w[:, 2] > base_height_threshold
    ang_vel_xy = asset.data.root_ang_vel_b[:, :2]
    return torch.exp(torch.sum(torch.square(ang_vel_xy), dim=1) * -2.0) * base_height.float()


# ═══════════════════════════════════════════════════════════════════
# Target rewards (post-standup, active when base_height > phase3)
# ═══════════════════════════════════════════════════════════════════

def _standup_gate(
    asset: Articulation, phase3_height: float = 0.31
) -> torch.Tensor:
    """Binary gate: 1.0 when robot is in the standup phase (base > phase3)."""
    return (asset.data.root_pos_w[:, 2] > phase3_height).float()


def target_ang_vel_xy_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase3_height: float = 0.31,
) -> torch.Tensor:
    """After standing, penalize angular velocity XY.

    Original: _reward_ang_vel_xy
    """
    asset: Articulation = env.scene[asset_cfg.name]
    gate = _standup_gate(asset, phase3_height)
    ang_vel_xy = asset.data.root_ang_vel_b[:, :2]
    return torch.exp(torch.sum(torch.square(ang_vel_xy), dim=1) * -2.0) * gate


def target_lin_vel_xy_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase3_height: float = 0.31,
) -> torch.Tensor:
    """After standing, penalize linear velocity XY (body drift).

    Original: _reward_lin_vel_xy
    """
    asset: Articulation = env.scene[asset_cfg.name]
    gate = _standup_gate(asset, phase3_height)
    lin_vel_xy = asset.data.root_lin_vel_b[:, :2]
    return torch.exp(torch.sum(torch.square(lin_vel_xy), dim=1) * -5.0) * gate


def target_base_height_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    base_name: str = "base_link",
    target_height: float = 0.44,
    phase3_height: float = 0.31,
) -> torch.Tensor:
    """After standing, keep base at target height.

    Original: _reward_target_base_height
    """
    asset: Articulation = env.scene[asset_cfg.name]
    gate = _standup_gate(asset, phase3_height)
    base_height = asset.data.root_pos_w[:, 2]
    return torch.exp(torch.abs(base_height - target_height) * -20.0) * gate


def target_orientation_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    phase3_height: float = 0.31,
) -> torch.Tensor:
    """After standing, keep body upright.

    Original: _reward_target_orientation
    """
    asset: Articulation = env.scene[asset_cfg.name]
    gate = _standup_gate(asset, phase3_height)
    proj_xy = asset.data.projected_gravity_b[:, :2]
    return torch.exp(torch.sum(torch.square(proj_xy), dim=1) * -5.0) * gate


def target_upper_dof_pos_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_names: list[str] | None = None,
    phase3_height: float = 0.31,
) -> torch.Tensor:
    """After standing, keep upper body joints near default positions.

    Original: _reward_target_upper_dof_pos
    """
    asset: Articulation = env.scene[asset_cfg.name]
    gate = _standup_gate(asset, phase3_height)

    if joint_names is None:
        joint_names = [
            "torsor_joint",
            "left_arm_pitch_joint", "left_arm_roll_joint", "left_elbow_pitch_joint",
            "right_arm_pitch_joint", "right_arm_roll_joint", "right_elbow_pitch_joint",
        ]
    idxs = asset.find_joints("|".join(joint_names))[0]
    dof_pos = asset.data.joint_pos[:, idxs]
    default_pos = asset.data.default_joint_pos[:, idxs]
    mse = torch.sum(torch.square(dof_pos - default_pos), dim=-1)
    reward = torch.exp(mse * -0.1)
    return reward * gate


def target_feet_height_var_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    left_foot_name: str = "left_feet_link",
    right_foot_name: str = "right_feet_link",
    phase3_height: float = 0.31,
) -> torch.Tensor:
    """After standing, both feet should be at similar heights.

    Original: _reward_feet_height_var
    """
    asset: Articulation = env.scene[asset_cfg.name]
    gate = _standup_gate(asset, phase3_height)
    left_id = asset.find_bodies(left_foot_name)[0][0]
    right_id = asset.find_bodies(right_foot_name)[0][0]
    left_z = asset.data.body_link_pos_w[:, left_id, 2]
    right_z = asset.data.body_link_pos_w[:, right_id, 2]
    diff = torch.abs(left_z - right_z)
    return torch.exp(diff.clamp(min=0.2) * -2.0) * gate


# ═══════════════════════════════════════════════════════════════════
# Termination penalty (global)
# ═══════════════════════════════════════════════════════════════════

def termination_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Global termination penalty — applied when episode ends.

    Original: _reward_termination in host_ground.py
    In HoST this is added to the total reward buffer.
    """
    return -1.0 * env.termination_manager.terminated.float()
