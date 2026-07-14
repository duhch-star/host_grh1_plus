from __future__ import annotations

import ast
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "legged_gym" / "legged_gym" / "envs" / "grh1_puls" / "grh1_puls_config_ground.py"
ENV_INIT_PATH = ROOT / "legged_gym" / "legged_gym" / "envs" / "__init__.py"
URDF_PATH = ROOT / "legged_gym" / "resources" / "robots" / "grh1-puls" / "urdf" / "grh1_puls_standup.urdf"
HOST_GROUND_PATH = ROOT / "legged_gym" / "legged_gym" / "envs" / "base" / "host_ground.py"


EXPECTED_JOINTS = [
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
    "torsor_joint",
    "left_arm_pitch_joint",
    "left_arm_roll_joint",
    "left_elbow_pitch_joint",
    "right_arm_pitch_joint",
    "right_arm_roll_joint",
    "right_elbow_pitch_joint",
]


def _parse_config_assignments() -> dict[str, object]:
    tree = ast.parse(CONFIG_PATH.read_text())
    values: dict[str, object] = {}

    class Visitor(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign) -> None:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        values[target.id] = ast.literal_eval(node.value)
                    except Exception:
                        pass
            self.generic_visit(node)

    Visitor().visit(tree)
    return values


def test_grh1_puls_standup_urdf_has_keyframes_and_expected_actuated_joints():
    root = ET.parse(URDF_PATH).getroot()
    joint_names = [joint.attrib["name"] for joint in root.findall("joint") if joint.attrib.get("type") != "fixed"]
    link_names = {link.attrib["name"] for link in root.findall("link")}

    assert joint_names == EXPECTED_JOINTS
    assert "keyframe_head_link" in link_names
    assert "left_foot_front_link" in link_names
    assert "right_foot_hind_link" in link_names


def test_grh1_puls_config_matches_17dof_observation_and_action_contract():
    values = _parse_config_assignments()

    assert values["GRH1_PULS_JOINTS"] == EXPECTED_JOINTS
    assert values["GRH1_PULS_NUM_DOFS"] == 17
    assert values["GRH1_PULS_ONE_STEP_OBS"] == 58
    assert values["GRH1_PULS_HISTORY_OBS"] == 348


def test_grh1_puls_config_uses_robot_specific_standup_reward_thresholds():
    values = _parse_config_assignments()

    assert 0.86 <= values["GRH1_PULS_TARGET_HEAD_HEIGHT"] <= 0.93
    assert 0.42 <= values["GRH1_PULS_BASE_HEIGHT_TARGET"] <= 0.48
    assert 0.17 <= values["GRH1_PULS_PHASE1_HEIGHT"] <= 0.20
    assert 0.39 <= values["GRH1_PULS_PHASE3_HEIGHT"] <= 0.44
    assert 55 <= values["GRH1_PULS_PULL_FORCE"] <= 75
    assert values["GRH1_PULS_ACTION_SCALE"] == 0.3


def test_grh1_puls_task_reward_requires_base_lift_not_just_head_height():
    source = CONFIG_PATH.read_text()

    assert "task_base_height = 1" in source
    assert "target_base_height_task = GRH1_PULS_PHASE3_HEIGHT" in source


def test_grh1_puls_force_curriculum_uses_root_height_until_pelvis_lifts():
    config_source = CONFIG_PATH.read_text()
    env_source = HOST_GROUND_PATH.read_text()

    assert 'force_curriculum_height_source = "root"' in config_source
    assert 'force_curriculum_height_source' in env_source
    assert 'self.root_states[env_ids, 2]' in env_source


def test_grh1_puls_task_is_registered_for_training():
    source = ENV_INIT_PATH.read_text()

    assert "GRH1PulsCfgGround" in source
    assert 'task_registry.register( "grh1_puls_ground"' in source
