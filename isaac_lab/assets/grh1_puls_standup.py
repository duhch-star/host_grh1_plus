# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
#
# Adapted for HoST standup task — GRH1-PULS with supine initial pose
# and increased stiffness for standing-up control.

"""Configuration for GRH1-Puls robot — Standup Task."""

import os
import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# HoST project root (isaac_lab/assets/ -> ../.. -> HoST/)
HOST_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Joint name lists ────────────────────────────────────────────

GRH1_PULS_STANDUP_JOINTS = [
    # legs (10 DOF)
    "left_leg_pitch_joint",
    "left_leg_roll_joint",
    "left_leg_yaw_joint",
    "left_knee_joint",
    "left_feet_joint",
    "right_leg_pitch_joint",
    "right_leg_roll_joint",
    "right_leg_yaw_joint",
    "right_knee_joint",
    "right_feet_joint",
    # torso (1 DOF)
    "torsor_joint",
    # arms (6 DOF)
    "left_arm_pitch_joint",
    "left_arm_roll_joint",
    "left_elbow_pitch_joint",
    "right_arm_pitch_joint",
    "right_arm_roll_joint",
    "right_elbow_pitch_joint",
]
"""All 17 actuated joints for standup training (full-body control)."""

GRH1_PULS_STANDUP_LOWER_JOINTS = [
    "left_leg_pitch_joint",
    "left_leg_roll_joint",
    "left_leg_yaw_joint",
    "left_knee_joint",
    "left_feet_joint",
    "right_leg_pitch_joint",
    "right_leg_roll_joint",
    "right_leg_yaw_joint",
    "right_knee_joint",
    "right_feet_joint",
]
"""Lower-body (leg) joints — 10 DOF. Used as the minimum action space."""

GRH1_PULS_STANDUP_UPPER_JOINTS = [
    "torsor_joint",
    "left_arm_pitch_joint",
    "left_arm_roll_joint",
    "left_elbow_pitch_joint",
    "right_arm_pitch_joint",
    "right_arm_roll_joint",
    "right_elbow_pitch_joint",
]
"""Upper-body joints — 7 DOF (1 torso + 6 arms)."""


# ── Mirror pairs for symmetry rewards ───────────────────────────

GRH1_PULS_STANDUP_MIRROR_JOINTS = [
    ["left_leg_pitch_joint", "right_leg_pitch_joint"],
    ["left_leg_roll_joint", "right_leg_roll_joint"],
    ["left_leg_yaw_joint", "right_leg_yaw_joint"],
    ["left_knee_joint", "right_knee_joint"],
    ["left_feet_joint", "right_feet_joint"],
    ["left_arm_pitch_joint", "right_arm_pitch_joint"],
    ["left_arm_roll_joint", "right_arm_roll_joint"],
    ["left_elbow_pitch_joint", "right_elbow_pitch_joint"],
]


# ── Body / link names for reward computation ────────────────────

# These match the link names in grh1_puls.urdf
BASE_LINK_NAME = "base_link"
LEFT_FOOT_LINK_NAME = "left_feet_link"
RIGHT_FOOT_LINK_NAME = "right_feet_link"
LEFT_KNEE_LINK_NAME = "left_knee_link"
RIGHT_KNEE_LINK_NAME = "right_knee_link"
LEFT_HIP_LINK_NAME = "left_leg_roll_link"       # hip roll link (after pitch+roll)
RIGHT_HIP_LINK_NAME = "right_leg_roll_link"
LEFT_SHOULDER_LINK_NAME = "left_arm_pitch_link"
RIGHT_SHOULDER_LINK_NAME = "right_arm_pitch_link"
LEFT_ELBOW_LINK_NAME = "left_elbow_pitch_link"
RIGHT_ELBOW_LINK_NAME = "right_elbow_pitch_link"
TORSO_LINK_NAME = "torsor_link"

# Body name patterns for regex matching
FOOT_LINK_PATTERN = ".*_feet_link"
KNEE_LINK_PATTERN = ".*_knee_link"
BODY_CONTACT_PATTERN = "^(?!.*_feet_link).*"   # everything except feet


# ── ArticulationCfg ─────────────────────────────────────────────

GRH1_PULS_STANDUP_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=f"{HOST_ROOT}/resources/robots/grh1-puls/urdf/grh1_puls.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    # Supine (face-up) initial pose — robot lying on its back
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.15),            # base ~15 cm above ground while lying
        rot=(1.0, 0.0, 0.0, 0.0),        # face-up: 180° around X (x=1, y=0, z=0, w=0)
        joint_pos={
            "left_leg_pitch_joint": -0.0,
            "left_leg_roll_joint": 0.0,
            "left_leg_yaw_joint": 0.0,
            "left_knee_joint": 0.0,
            "left_feet_joint": -0.0,
            "right_leg_pitch_joint": -0.0,
            "right_leg_roll_joint": 0.0,
            "right_leg_yaw_joint": 0.0,
            "right_knee_joint": 0.0,
            "right_feet_joint": -0.0,
            "torsor_joint": 0.0,
            "left_arm_pitch_joint": 0.0,
            "left_arm_roll_joint": 0.0,
            "left_elbow_pitch_joint": 0.8,
            "right_arm_pitch_joint": 0.0,
            "right_arm_roll_joint": 0.0,
            "right_elbow_pitch_joint": 0.8,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,   # HoST: 90% soft limit
    actuators={
        # Leg actuators — higher stiffness for standup
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[
                "left_leg_pitch_joint",
                "left_leg_roll_joint",
                "left_leg_yaw_joint",
                "left_knee_joint",
                "right_leg_pitch_joint",
                "right_leg_roll_joint",
                "right_leg_yaw_joint",
                "right_knee_joint",
            ],
            effort_limit=17.0,
            velocity_limit=18.0,
            stiffness=60.0,          # raised from 25 for standup (G1 hip=150 equiv scaled)
            damping=4.0,             # raised from 2
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=5,
        ),
        # Ankle actuators
        "ankles": DelayedPDActuatorCfg(
            joint_names_expr=[
                "left_feet_joint",
                "right_feet_joint",
            ],
            effort_limit=17.0,
            velocity_limit=18.0,
            stiffness=40.0,          # raised from 25 (G1 ankle=40 equiv)
            damping=2.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=5,
        ),
        # Torso actuator
        "torso": DelayedPDActuatorCfg(
            joint_names_expr=["torsor_joint"],
            effort_limit=17.0,          # URDF: 17 Nm (full joint capability for standup)
            velocity_limit=18.0,
            stiffness=60.0,
            damping=4.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=5,
        ),
        # Arm actuators
        "arms": DelayedPDActuatorCfg(
            joint_names_expr=[
                "left_arm_pitch_joint",
                "left_arm_roll_joint",
                "left_elbow_pitch_joint",
                "right_arm_pitch_joint",
                "right_arm_roll_joint",
                "right_elbow_pitch_joint",
            ],
            effort_limit=1.6,           # URDF: 1.6 Nm (arms are lightweight)
            velocity_limit=18.0,
            stiffness=40.0,             # raised from 25
            damping=2.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=5,
        ),
    },
)
"""Configuration for GRH1-Puls robot for standup task.

Key changes from the locomotion config:
- Supine (face-up) initial pose
- Higher PD stiffness for legs/torso/arms
- 90% soft joint position limits (matching HoST convention)
"""
