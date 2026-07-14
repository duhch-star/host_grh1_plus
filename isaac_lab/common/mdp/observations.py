# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def joint_pos_rel_without_wheel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The joint positions of the asset w.r.t. the default joint positions.(Without the wheel joints)"""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos_rel = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    joint_pos_rel[:, wheel_asset_cfg.joint_ids] = 0
    return joint_pos_rel


def soccer_command_with_velocity(
    env: ManagerBasedEnv, command_name: str = "base_velocity"
) -> torch.Tensor:
    """Return a 26-D command vector matching the soccer project's ``generated_commands``.

    First 3 dims carry the base-velocity command (lin_vel_x, lin_vel_y, ang_vel_z)
    so the GRH1 policy learns locomotion.  The remaining 23 dims are zero-padded to
    match the soccer project's motion-reference format (13 joint positions + 13 joint
    velocities).  This keeps the observation dimension identical to the soccer pipeline.
    """
    command = env.command_manager.get_command(command_name)  # (N, 3)
    padding = torch.zeros(env.num_envs, 23, device=command.device, dtype=command.dtype)
    return torch.cat([command, padding], dim=-1)


def constant_zeros(env: ManagerBasedEnv, dim: int) -> torch.Tensor:
    """Return a (num_envs, dim) tensor of zeros — used to pad soccer-specific observations."""
    return torch.zeros(env.num_envs, dim, device=env.device, dtype=torch.float32)


def ball_position_relative(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """Ball position relative to base_link in robot's local frame (X=fwd, Y=left, Z=up).

    If the soccer_ball RigidObject is not registered in the scene, falls back to
    random positions matching the GRH1 soccer ``_compute_soccer_ball_positions_grh1``
    distribution: X ∈ (0.5, 2.0), Y ∈ (-0.3, 0.3), Z ≈ 0.11.
    """
    N = env.num_envs
    dev = env.device

    try:
        ball: RigidObject = env.scene[ball_cfg.name]
        robot: Articulation = env.scene[robot_cfg.name]

        ball_pos_w = ball.data.root_pos_w       # (N, 3)
        base_pos_w = robot.data.root_pos_w       # (N, 3)
        base_quat_w = robot.data.root_quat_w     # (N, 4) w,x,y,z

        rel_pos_w = ball_pos_w - base_pos_w
        # Rotate world-frame relative vector into robot's local frame
        rel_pos_local = quat_apply_inverse(base_quat_w, rel_pos_w)
        return rel_pos_local
    except (KeyError, AttributeError):
        return torch.column_stack([
            torch.empty(N, device=dev).uniform_(0.5, 2.0),
            torch.empty(N, device=dev).uniform_(-0.3, 0.3),
            torch.full((N,), 0.11, device=dev),
        ])


def random_destination(env: ManagerBasedEnv) -> torch.Tensor:
    """Return (num_envs, 3) destination positions matching Stage 2/3 destination generation.

    ``_update_destination_points`` computes destination = ball + (3m ± 1.5m) ahead +
    ± 1.5m perpendicular scatter.  Ranges approximate the resulting distribution:
        X ∈ (1.0, 6.5)   — ball-to-destination, farther than ball
        Y ∈ (-1.0, 1.0)  — wider lateral scatter
        Z ≈ 0.11          — same height as ball
    """
    N = env.num_envs
    dev = env.device
    return torch.column_stack([
        torch.empty(N, device=dev).uniform_(1.0, 6.5),
        torch.empty(N, device=dev).uniform_(-1.0, 1.0),
        torch.full((N,), 0.11, device=dev),
    ])


def base_euler(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Base roll, pitch, yaw (XYZ extrinsic / ZYX intrinsic) computed from root quaternion."""
    asset: Articulation = env.scene[asset_cfg.name]
    q = asset.data.root_quat_w  # (N, 4)  [w, x, y, z]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # roll  (rotation around X)
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr, cosr)
    # pitch (rotation around Y)
    sinp = 2.0 * (w * y - z * x)
    pitch = torch.asin(torch.clamp(sinp, -1.0, 1.0))
    # yaw   (rotation around Z)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny, cosy)
    return torch.stack([roll, pitch, yaw], dim=-1)


def phase(env: ManagerBasedRLEnv, cycle_time: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf") or env.episode_length_buf is None:
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    phase = env.episode_length_buf[:, None] * env.step_dt / cycle_time
    phase_tensor = torch.cat([torch.sin(2 * torch.pi * phase), torch.cos(2 * torch.pi * phase)], dim=-1)
    return phase_tensor


def history_stacked_obs(
    env: ManagerBasedRLEnv,
    history_length: int,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    cycle_time: float,
    action_delay_min_ms: float = 0.0,
    action_delay_max_ms: float = 0.0,
) -> torch.Tensor:
    """Single observation term: stack ``history_length`` frames of MuJoCo-format obs.

    Per-frame: phase(2) + cmd(3) + dof_pos(N) + dof_vel(N) + actions(M)
               + ang_vel(3) + base_euler(3)

    Total returned: single_frame_dim * history_length.

    On episode reset the buffer is zeroed for the affected environments.

    Args:
        action_delay_min_ms / action_delay_max_ms: motor delay range in milliseconds.
            The observation's actions term uses a delayed version of the true action.
            Each env gets a random delay from [min, max] on reset, converted to whole
            steps (each step = env.step_dt seconds).  0 means no delay.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    step_dt_ms = env.step_dt * 1000.0

    # ---- action delay buffer (per-env ring buffer) ----
    delay_buf_name = "_act_delay_buf"
    delay_steps_name = "_act_delay_steps"
    delay_ptr_name = "_act_delay_ptr"
    max_delay_steps = int(action_delay_max_ms / step_dt_ms) + 1  # upper bound

    if not hasattr(env, delay_buf_name) or getattr(env, delay_buf_name) is None:
        act_dim = env.action_manager.action.shape[-1]
        buf = torch.zeros(env.num_envs, max_delay_steps + 1, act_dim,
                          device=env.device, dtype=torch.float32)
        steps = torch.randint(
            int(action_delay_min_ms / step_dt_ms),
            int(action_delay_max_ms / step_dt_ms) + 1,
            (env.num_envs,), device=env.device,
        )
        ptr = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        setattr(env, delay_buf_name, buf)
        setattr(env, delay_steps_name, steps)
        setattr(env, delay_ptr_name, ptr)

    buf = getattr(env, delay_buf_name)
    steps = getattr(env, delay_steps_name)
    ptr = getattr(env, delay_ptr_name)

    # push current action into ring buffer
    cur_act = env.action_manager.action  # (N, M)
    # wrap-around pointer
    ptr_new = (ptr + 1) % (max_delay_steps + 1)
    buf[torch.arange(env.num_envs, device=env.device), ptr_new] = cur_act
    setattr(env, delay_ptr_name, ptr_new)

    # read delayed action:  index = (ptr_new - steps) wrapped
    read_idx = (ptr_new - steps) % (max_delay_steps + 1)
    delayed_actions = buf[torch.arange(env.num_envs, device=env.device), read_idx]

    # ---- single frame ----
    # phase
    if not hasattr(env, "episode_length_buf") or env.episode_length_buf is None:
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    p = env.episode_length_buf[:, None] * env.step_dt / cycle_time
    phase_sin_cos = torch.cat([torch.sin(2 * torch.pi * p), torch.cos(2 * torch.pi * p)], dim=-1)
    # commands (3)
    commands = env.command_manager.get_command(command_name)
    # dof pos/vel (N each)
    jp = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    jv = asset.data.joint_vel[:, asset_cfg.joint_ids]
    # actions (M) — use DELAYED actions
    actions = delayed_actions
    # ang_vel (3)
    ang_vel = asset.data.root_ang_vel_b
    # base_euler (3)
    q = asset.data.root_quat_w
    w, x, y, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = torch.atan2(2.0 * (w * x + y * z_), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z_ * x), -1.0, 1.0))
    yaw = torch.atan2(2.0 * (w * z_ + x * y), 1.0 - 2.0 * (y * y + z_ * z_))
    base_euler = torch.stack([roll, pitch, yaw], dim=-1)

    current = torch.cat([phase_sin_cos, commands, jp, jv, actions, ang_vel, base_euler], dim=-1)
    single_dim = current.shape[-1]

    # ---- ring buffer ----
    buf_name = "_hist_obs_buf"
    if not hasattr(env, buf_name) or getattr(env, buf_name) is None:
        buf = torch.zeros(env.num_envs, history_length, single_dim, device=env.device, dtype=torch.float32)
        setattr(env, buf_name, buf)
        # register reset hook to zero buffer for reset envs
        if hasattr(env, "reset_buf") and env.reset_buf is not None:

            def _zero_reset_buf(reset_ids):
                b = getattr(env, buf_name, None)
                if b is not None:
                    b[reset_ids] = 0.0

            env.reset_buf.register_callback(_zero_reset_buf)

    buf = getattr(env, buf_name)
    buf = torch.cat([buf[:, 1:], current.unsqueeze(1)], dim=1)
    setattr(env, buf_name, buf)

    return buf.reshape(env.num_envs, -1)
