# HoST standup environment configuration.
#
# Inherits from the copied LocomotionVelocityRoughEnvCfg and overrides
# everything needed for the standup task: robot, actions, observations,
# rewards (30+ terms), terminations, events (pulling force), and curriculum.

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

# Import the merged mdp namespace (isaaclab.envs.mdp + isaaclab_tasks...mdp + local overrides)
import isaac_lab.common.mdp as mdp
from isaac_lab.tasks.standup.mdp import events as standup_events
from isaac_lab.tasks.standup.mdp import observations as standup_obs
from isaac_lab.tasks.standup.mdp import rewards as standup_rewards
from isaac_lab.tasks.standup.mdp import terminations as standup_terminations
from isaac_lab.assets.grh1_puls_standup import (
    GRH1_PULS_STANDUP_CFG,
    GRH1_PULS_STANDUP_JOINTS,
    GRH1_PULS_STANDUP_LOWER_JOINTS,
    GRH1_PULS_STANDUP_UPPER_JOINTS,
    GRH1_PULS_STANDUP_MIRROR_JOINTS,
    BASE_LINK_NAME,
    FOOT_LINK_PATTERN,
    BODY_CONTACT_PATTERN,
)


# ═══════════════════════════════════════════════════════════════════
# Scene
# ═══════════════════════════════════════════════════════════════════

@configclass
class StandupSceneCfg(InteractiveSceneCfg):
    """Scene with flat terrain, GRH1-PULS robot, and contact sensors."""

    num_envs = 4096
    env_spacing = 3.0   # Required by InteractiveSceneCfg

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG.replace(
            size=(8.0, 8.0),
            num_rows=1,
            num_cols=1,
        ),
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=0.8,
            dynamic_friction=0.7,
            restitution=0.3,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = GRH1_PULS_STANDUP_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    # contact_forces sensor configured but disabled initially for debug
    # contact_forces = ContactSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/.*",
    #     history_length=3,
    #     track_air_time=True,
    #     update_period=0.0,
    # )


# ═══════════════════════════════════════════════════════════════════
# Actions
# ═══════════════════════════════════════════════════════════════════

@configclass
class StandupActionsCfg:
    """Joint position actions — all 17 DOF."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=GRH1_PULS_STANDUP_JOINTS,
        scale=0.3,                 # HoST: action_scale starts at 1.0 → 0.25; Isaac Lab fixed 0.3
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        preserve_order=True,
    )


# ═══════════════════════════════════════════════════════════════════
# Observations
# ═══════════════════════════════════════════════════════════════════

@configclass
class StandupObservationsCfg:
    """Observations with 6-frame history (matching HoST 456-dim input)."""

    @configclass
    class PolicyCfg(ObsGroup):
        history_stacked = ObsTerm(
            func=standup_obs.history_stacked_standup,
            params={
                "history_length": 6,
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=GRH1_PULS_STANDUP_JOINTS, preserve_order=True
                ),
                "command_name": None,     # No velocity commands in standup
            },
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Critic observation — privileged info (no noise, no history needed)."""
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=GRH1_PULS_STANDUP_JOINTS, preserve_order=True
                )
            },
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=GRH1_PULS_STANDUP_JOINTS, preserve_order=True
                )
            },
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# ═══════════════════════════════════════════════════════════════════
# Rewards — 4 groups: task, regu, style, target
# ═══════════════════════════════════════════════════════════════════

@configclass
class StandupRewardsCfg:
    """HoST standup rewards — Gaussian product form for task, additive for others.

    Total reward:
      total = 2.5 × task_product + 0.1 × sum(regu_terms) + 1.0 × sum(style_terms) + 1.0 × sum(target_terms)

    where task_product = orientation_reward × head_height_reward  (both in [0, 1])

    This matches the original HoST reward structure:
      https://github.com/OpenRobotLab/HoST/blob/main/legged_gym/legged_gym/envs/base/host_ground.py
    """

    # ── Task group (PRODUCT form — the core HoST innovation) ─────

    task_product = RewTerm(
        func=standup_rewards.task_product_reward,
        weight=2.5,
        params={
            "orientation_threshold": 0.99,
            "head_body_name": BASE_LINK_NAME,
            "foot_body_pattern": FOOT_LINK_PATTERN,
            "target_head_height": 0.52,
        },
    )

    # ── Regu group (penalties) ───────────────────────────────────

    dof_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.01,
    )

    joint_torques = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.5e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    joint_power = RewTerm(
        func=standup_rewards.joint_power_penalty,
        weight=-2.5e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    dof_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    smoothness = RewTerm(
        func=standup_rewards.smoothness_penalty,
        weight=-0.01,
    )

    torque_limits = RewTerm(
        func=standup_rewards.torque_limits_penalty,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    dof_pos_limits = RewTerm(
        func=standup_rewards.dof_pos_limits_penalty,
        weight=-100.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    dof_vel_limits = RewTerm(
        func=standup_rewards.dof_vel_limits_penalty,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    # ── Style group (motion style constraints) ───────────────────

    waist_deviation = RewTerm(
        func=standup_rewards.waist_deviation_penalty,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "limit": 1.4},
    )

    hip_yaw_deviation = RewTerm(
        func=standup_rewards.hip_yaw_deviation_penalty,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    hip_roll_deviation = RewTerm(
        func=standup_rewards.hip_roll_deviation_penalty,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    hip_pitch_deviation = RewTerm(
        func=standup_rewards.hip_pitch_deviation_penalty,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS),
            "limit_high": 2.2,
            "limit_low": 0.5,
        },
    )

    knee_deviation = RewTerm(
        func=standup_rewards.knee_deviation_penalty,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS)},
    )

    shoulder_roll_deviation = RewTerm(
        func=standup_rewards.shoulder_roll_deviation_penalty,
        weight=-2.5,
    )

    shank_orientation = RewTerm(
        func=standup_rewards.shank_orientation_reward,
        weight=10.0,
        params={
            "left_knee_name": "left_knee_link",
            "right_knee_name": "right_knee_link",
            "left_foot_name": "left_feet_link",
            "right_foot_name": "right_feet_link",
            "base_height_threshold": 0.18,
        },
    )

    ground_parallel = RewTerm(
        func=standup_rewards.ground_parallel_reward,
        weight=20.0,
        params={
            "left_foot_name": "left_feet_link",
            "right_foot_name": "right_feet_link",
        },
    )

    feet_distance = RewTerm(
        func=standup_rewards.feet_distance_penalty,
        weight=-10.0,
        params={
            "left_foot_name": "left_feet_link",
            "right_foot_name": "right_feet_link",
        },
    )

    left_foot_displacement = RewTerm(
        func=standup_rewards.foot_displacement_reward,
        weight=2.5,
        params={
            "foot_name": "left_feet_link",
            "base_name": BASE_LINK_NAME,
            "height_threshold": 0.05,
            "standup_height": 0.31,
        },
    )

    right_foot_displacement = RewTerm(
        func=standup_rewards.foot_displacement_reward,
        weight=2.5,
        params={
            "foot_name": "right_feet_link",
            "base_name": BASE_LINK_NAME,
            "height_threshold": 0.05,
            "standup_height": 0.31,
        },
    )

    style_ang_vel_xy = RewTerm(
        func=standup_rewards.style_ang_vel_xy_reward,
        weight=1.0,
        params={"base_height_threshold": 0.18},
    )

    # ── Target group (post-standup maintenance) ──────────────────

    target_ang_vel_xy = RewTerm(
        func=standup_rewards.target_ang_vel_xy_reward,
        weight=10.0,
        params={"phase3_height": 0.31},
    )

    target_lin_vel_xy = RewTerm(
        func=standup_rewards.target_lin_vel_xy_reward,
        weight=10.0,
        params={"phase3_height": 0.31},
    )

    target_base_height = RewTerm(
        func=standup_rewards.target_base_height_reward,
        weight=10.0,
        params={
            "base_name": BASE_LINK_NAME,
            "target_height": 0.44,
            "phase3_height": 0.31,
        },
    )

    target_orientation = RewTerm(
        func=standup_rewards.target_orientation_reward,
        weight=10.0,
        params={"phase3_height": 0.31},
    )

    target_upper_dof_pos = RewTerm(
        func=standup_rewards.target_upper_dof_pos_reward,
        weight=10.0,
        params={
            "joint_names": GRH1_PULS_STANDUP_UPPER_JOINTS,
            "phase3_height": 0.31,
        },
    )

    target_feet_height_var = RewTerm(
        func=standup_rewards.target_feet_height_var_reward,
        weight=2.5,
        params={
            "left_foot_name": "left_feet_link",
            "right_foot_name": "right_feet_link",
            "phase3_height": 0.31,
        },
    )

    # ── Global penalty ───────────────────────────────────────────

    termination_penalty = RewTerm(
        func=standup_rewards.termination_penalty,
        weight=1.0,
    )


# ═══════════════════════════════════════════════════════════════════
# Terminations
# ═══════════════════════════════════════════════════════════════════

@configclass
class StandupTerminationsCfg:
    """Termination conditions for standup task."""

    episode_timeout = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )

    # illegal_contact disabled — requires ContactSensor which is skipped for now
    # illegal_contact = DoneTerm(
    #     func=standup_terminations.illegal_contact,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=BODY_CONTACT_PATTERN),
    #         "threshold": 1.0,
    #     },
    # )

    dof_vel_violation = DoneTerm(
        func=standup_terminations.dof_vel_violation,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS),
            "vel_limit": 300.0,
        },
    )

    base_vel_violation = DoneTerm(
        func=standup_terminations.base_vel_violation,
        params={"vel_limit": 20.0},
    )


# ═══════════════════════════════════════════════════════════════════
# Events
# ═══════════════════════════════════════════════════════════════════

@configclass
class StandupEventsCfg:
    """Domain randomization + pulling force events."""

    # Reset joint positions with random offset (HoST: _reset_dofs)
    randomize_joint_positions = EventTerm(
        func=standup_events.randomize_initial_joint_positions,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS),
            "scale_range": (0.9, 1.1),
            "offset_range": (-0.1, 0.1),
        },
    )

    # Pulling force — applied every step
    lifting_force = EventTerm(
        func=standup_events.apply_lifting_force,   # Note: requires custom mode integration
        mode="interval",
        interval_range_s=(0.02, 0.02),              # every sim step (50Hz base)
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "force": 60.0,                           # initial force (~60% gravity)
        },
    )

    # ── Standard domain randomization (Isaac Lab 5.1 built-in) ───
    # All function names verified against:
    #   isaaclab.envs.mdp (Isaac Lab 5.1 source)

    # Friction & restitution randomization (matches G1: friction [0.1, 1.0], restitution [0.0, 1.0])
    randomize_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.4, 1.0),
            "dynamic_friction_range": (0.4, 0.8),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    # Base mass randomization (scale operation: 0.8x ~ 1.6x, matches G1 link_mass [0.8, 1.2])
    # Using scale instead of add to avoid negative mass on lightweight links.
    randomize_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_link"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    # PD gain randomization (matches G1: Kp/Kd [0.85, 1.15])
    randomize_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_STANDUP_JOINTS),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
        },
    )


# ═══════════════════════════════════════════════════════════════════
# Curriculum
# ═══════════════════════════════════════════════════════════════════

@configclass
class StandupCurriculumCfg:
    """Lifting force curriculum — reduce force as robot learns to stand.

    Every episode reset, checks if mean head height exceeds the threshold.
    If so, reduces the pulling force by `force_reduction` (clamped at min_force).
    """

    lifting_force_curriculum = CurrTerm(
        func=standup_events.lifting_force_curriculum,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "threshold_height": 0.38,       # 70% of GRH1-PULS stand height
            "force_reduction": 20.0,        # reduce force by 20N each time
            "min_force": 0.0,               # never go below zero
        },
    )


# ═══════════════════════════════════════════════════════════════════
# Main Environment Config
# ═══════════════════════════════════════════════════════════════════

@configclass
class StandupEnvCfg(ManagerBasedRLEnvCfg):
    """HoST standup environment — GRH1-PULS learning to stand from supine.

    Key differences from LocomotionVelocityRoughEnvCfg:
    - Robot starts supine (face-up)
    - No velocity commands — pure standing task
    - Pulling force assists early learning (curriculum removes it)
    - 30+ reward terms in 4 groups (task/regu/style/target)
    - History-stacked observations (6 frames)
    """

    # ── Environment ──────────────────────────────────────────────
    decimation = 2                          # 100 Hz policy (Isaac Lab default)
    episode_length_s = 10.0                 # HoST: 10s episodes
    num_envs = 4096                         # HoST default

    # ── Simulation ───────────────────────────────────────────────
    # Use a fresh SimConfig instance to avoid mutating the base class.
    # dt=0.005 gives 200 Hz physics; with decimation=2 → 100 Hz policy.
    sim = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=2,
        gravity=(0.0, 0.0, -9.81),
        physx=sim_utils.PhysxCfg(
            solver_type=1,                        # 1 = TGS
            min_position_iteration_count=8,
            max_position_iteration_count=8,
            min_velocity_iteration_count=1,
            max_velocity_iteration_count=1,
            bounce_threshold_velocity=0.5,
        ),
    )

    # ── Scene ────────────────────────────────────────────────────
    scene: StandupSceneCfg = StandupSceneCfg()

    # ── Actions ──────────────────────────────────────────────────
    actions: StandupActionsCfg = StandupActionsCfg()

    # ── Observations ─────────────────────────────────────────────
    observations: StandupObservationsCfg = StandupObservationsCfg()

    # ── Rewards ──────────────────────────────────────────────────
    rewards: StandupRewardsCfg = StandupRewardsCfg()

    # ── Terminations ─────────────────────────────────────────────
    terminations: StandupTerminationsCfg = StandupTerminationsCfg()

    # ── Events ───────────────────────────────────────────────────
    events: StandupEventsCfg = StandupEventsCfg()

    # ── Curriculum ───────────────────────────────────────────────
    curriculum: StandupCurriculumCfg = StandupCurriculumCfg()

    seed = 1

    # ── Commands (disabled for standup) ──────────────────────────
    commands = None


# ═══════════════════════════════════════════════════════════════════
# Shortcut names
# ═══════════════════════════════════════════════════════════════════

StandupEnvCfg = StandupEnvCfg
"""Main standup environment configuration class."""
