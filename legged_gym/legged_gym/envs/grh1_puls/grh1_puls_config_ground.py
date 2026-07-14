from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


GRH1_PULS_JOINTS = [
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

GRH1_PULS_NUM_DOFS = 17
GRH1_PULS_ONE_STEP_OBS = 58
GRH1_PULS_HISTORY_OBS = 348
GRH1_PULS_ACTION_SCALE = 0.3
GRH1_PULS_TARGET_HEAD_HEIGHT = 0.88
GRH1_PULS_BASE_HEIGHT_TARGET = 0.44
GRH1_PULS_PHASE1_HEIGHT = 0.18
GRH1_PULS_PHASE3_HEIGHT = 0.40
GRH1_PULS_PULL_FORCE = 65


class GRH1PulsCfg(LeggedRobotCfg):
    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.16]
        rot = [0.0, -1.0, 0.0, 1.0]
        target_joint_angles = {
            "left_leg_pitch_joint": 0.0,
            "left_leg_roll_joint": 0.0,
            "left_leg_yaw_joint": 0.0,
            "left_knee_joint": 0.25,
            "left_feet_joint": -0.15,
            "right_leg_pitch_joint": 0.0,
            "right_leg_roll_joint": 0.0,
            "right_leg_yaw_joint": 0.0,
            "right_knee_joint": 0.25,
            "right_feet_joint": -0.15,
            "torsor_joint": 0.0,
            "left_arm_pitch_joint": 0.0,
            "left_arm_roll_joint": 0.20,
            "left_elbow_pitch_joint": 0.4,
            "right_arm_pitch_joint": 0.0,
            "right_arm_roll_joint": -0.20,
            "right_elbow_pitch_joint": 0.4,
        }
        default_joint_angles = {
            "left_leg_pitch_joint": 0.0,
            "left_leg_roll_joint": 0.0,
            "left_leg_yaw_joint": 0.0,
            "left_knee_joint": 0.0,
            "left_feet_joint": 0.0,
            "right_leg_pitch_joint": 0.0,
            "right_leg_roll_joint": 0.0,
            "right_leg_yaw_joint": 0.0,
            "right_knee_joint": 0.0,
            "right_feet_joint": 0.0,
            "torsor_joint": 0.0,
            "left_arm_pitch_joint": 0.0,
            "left_arm_roll_joint": 0.0,
            "left_elbow_pitch_joint": 0.6,
            "right_arm_pitch_joint": 0.0,
            "right_arm_roll_joint": 0.0,
            "right_elbow_pitch_joint": 0.6,
        }

    class env(LeggedRobotCfg.env):
        num_one_step_observations = GRH1_PULS_ONE_STEP_OBS
        num_actions = GRH1_PULS_NUM_DOFS
        num_dofs = GRH1_PULS_NUM_DOFS
        num_actor_history = 6
        num_observations = GRH1_PULS_HISTORY_OBS
        episode_length_s = 10
        unactuated_timesteps = 30

    class control(LeggedRobotCfg.control):
        control_type = "P"
        stiffness = {
            "leg_pitch": 60,
            "leg_roll": 60,
            "leg_yaw": 45,
            "knee": 60,
            "feet": 40,
            "torsor": 60,
            "arm_pitch": 20,
            "arm_roll": 20,
            "elbow": 15,
        }
        damping = {
            "leg_pitch": 4,
            "leg_roll": 4,
            "leg_yaw": 3,
            "knee": 4,
            "feet": 2,
            "torsor": 4,
            "arm_pitch": 1.5,
            "arm_roll": 1.5,
            "elbow": 1.0,
        }
        action_scale = GRH1_PULS_ACTION_SCALE
        decimation = 4

    class terrain:
        mesh_type = "plane"
        horizontal_scale = 0.1
        vertical_scale = 0.005
        border_size = 25
        curriculum = True
        static_friction = 0.8
        dynamic_friction = 0.7
        restitution = 0.3
        measure_heights = True
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False
        terrain_kwargs = None
        max_init_terrain_level = 5
        terrain_length = 8.0
        terrain_width = 8.0
        num_rows = 1
        num_cols = 20
        terrain_proportions = [1, 0.0, 0, 0, 0]
        slope_treshold = 0.75

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/grh1-puls/urdf/grh1_puls_standup.urdf"
        name = "grh1_puls"
        left_foot_name = "left_feet_link"
        right_foot_name = "right_feet_link"
        left_knee_name = "left_knee"
        right_knee_name = "right_knee"
        foot_name = "feet_link"
        penalize_contacts_on = ["arm", "elbow", "torsor", "knee", "leg_pitch", "leg_roll"]
        terminate_after_contacts_on = []

        left_shoulder_name = "left_arm_pitch"
        right_shoulder_name = "right_arm_pitch"

        left_leg_joints = ["left_leg_pitch_joint", "left_leg_roll_joint", "left_leg_yaw_joint", "left_knee_joint", "left_feet_joint"]
        right_leg_joints = ["right_leg_pitch_joint", "right_leg_roll_joint", "right_leg_yaw_joint", "right_knee_joint", "right_feet_joint"]
        left_hip_joints = ["left_leg_yaw_joint"]
        right_hip_joints = ["right_leg_yaw_joint"]
        left_hip_roll_joints = ["left_leg_roll_joint"]
        right_hip_roll_joints = ["right_leg_roll_joint"]
        left_hip_pitch_joints = ["left_leg_pitch_joint"]
        right_hip_pitch_joints = ["right_leg_pitch_joint"]

        left_shoulder_roll_joints = ["left_arm_roll_joint"]
        right_shoulder_roll_joints = ["right_arm_roll_joint"]

        left_knee_joints = ["left_knee_joint"]
        right_knee_joints = ["right_knee_joint"]

        left_arm_joints = ["left_arm_pitch_joint", "left_arm_roll_joint", "left_elbow_pitch_joint"]
        right_arm_joints = ["right_arm_pitch_joint", "right_arm_roll_joint", "right_elbow_pitch_joint"]
        waist_joints = ["torsor_joint"]
        knee_joints = ["left_knee_joint", "right_knee_joint"]
        ankle_joints = ["left_feet_joint", "right_feet_joint"]

        keyframe_name = "keyframe"
        head_name = "keyframe_head"

        trunk_names = ["base_link", "torsor_link"]
        base_name = "base_link"
        payload_name = "base_link"

        left_upper_body_names = ["left_arm_pitch", "left_elbow"]
        right_upper_body_names = ["right_arm_pitch", "right_elbow"]
        left_lower_body_names = ["left_leg_pitch", "left_feet", "left_knee"]
        right_lower_body_names = ["right_leg_pitch", "right_feet", "right_knee"]

        left_ankle_names = ["left_foot_front", "left_foot_mid", "left_foot_hind"]
        right_ankle_names = ["right_foot_front", "right_foot_mid", "right_foot_hind"]

        density = 0.001
        angular_damping = 0.01
        linear_damping = 0.01
        max_angular_velocity = 1000.0
        max_linear_velocity = 1000.0
        armature = 0.01
        thickness = 0.01
        self_collisions = 0
        flip_visual_attachments = False

    class rewards(LeggedRobotCfg.rewards):
        soft_dof_pos_limit = 0.9
        soft_dof_vel_limit = 0.9
        base_height_target = GRH1_PULS_BASE_HEIGHT_TARGET
        only_positive_rewards = False
        orientation_sigma = 1
        is_gaussian = True
        target_head_height = GRH1_PULS_TARGET_HEAD_HEIGHT
        target_head_margin = GRH1_PULS_TARGET_HEAD_HEIGHT
        target_base_height_task = GRH1_PULS_PHASE3_HEIGHT
        target_base_height_task_margin = GRH1_PULS_PHASE3_HEIGHT
        target_base_height_phase1 = GRH1_PULS_PHASE1_HEIGHT
        target_base_height_phase2 = GRH1_PULS_PHASE1_HEIGHT
        target_base_height_phase3 = GRH1_PULS_PHASE3_HEIGHT
        orientation_threshold = 0.99
        left_foot_displacement_sigma = -2
        right_foot_displacement_sigma = -2
        target_dof_pos_sigma = -0.1
        tracking_sigma = 0.25

        reward_groups = ["task", "regu", "style", "target"]
        num_reward_groups = len(reward_groups)
        reward_group_weights = [2.5, 0.1, 1, 1]

        class scales:
            task_orientation = 1
            task_head_height = 1
            task_base_height = 1

    class constraints(LeggedRobotCfg.rewards):
        is_gaussian = True
        target_head_height = GRH1_PULS_TARGET_HEAD_HEIGHT
        target_head_margin = GRH1_PULS_TARGET_HEAD_HEIGHT
        orientation_height_threshold = 0.9
        target_base_height = GRH1_PULS_BASE_HEIGHT_TARGET

        left_foot_displacement_sigma = -2
        right_foot_displacement_sigma = -2
        hip_yaw_var_sigma = -2
        target_dof_pos_sigma = -0.1
        post_task = False

        hip_yaw_limit = 0.085
        hip_roll_limit_high = 1.0
        hip_roll_limit_low = 0.85
        knee_limit_high = 2.6
        knee_limit_low = -0.08
        shoulder_roll_left_min = -0.08
        shoulder_roll_right_max = 0.08
        feet_distance_threshold = 0.42

        class scales:
            regu_dof_acc = -2.5e-7
            regu_action_rate = -0.01
            regu_smoothness = -0.01
            regu_torques = -2.5e-6
            regu_joint_power = -2.5e-5
            regu_dof_vel = -1e-3
            regu_joint_tracking_error = -0.00025
            regu_dof_pos_limits = -100.0
            regu_dof_vel_limits = -1

            style_waist_deviation = -10
            style_hip_yaw_deviation = -10
            style_hip_roll_deviation = -10
            style_shoulder_roll_deviation = -2.5
            style_left_foot_displacement = 2.5
            style_right_foot_displacement = 2.5
            style_knee_deviation = -0.25
            style_shank_orientation = 10
            style_ground_parallel = 20
            style_feet_distance = -10
            style_style_ang_vel_xy = 1

            target_ang_vel_xy = 10
            target_lin_vel_xy = 10
            target_feet_height_var = 2.5
            target_target_upper_dof_pos = 10
            target_target_orientation = 10
            target_target_base_height = 10

    class domain_rand:
        use_random = True
        randomize_actuation_offset = use_random
        actuation_offset_range = [-0.05, 0.05]
        randomize_motor_strength = use_random
        motor_strength_range = [0.9, 1.1]
        randomize_payload_mass = use_random
        payload_mass_range = [-1.0, 2.0]
        randomize_com_displacement = use_random
        com_displacement_range = [-0.02, 0.02]
        randomize_link_mass = use_random
        link_mass_range = [0.85, 1.15]
        randomize_friction = use_random
        friction_range = [0.2, 1.0]
        randomize_restitution = use_random
        restitution_range = [0.0, 0.2]
        randomize_kp = use_random
        kp_range = [0.85, 1.15]
        randomize_kd = use_random
        kd_range = [0.85, 1.15]
        randomize_initial_joint_pos = True
        initial_joint_pos_scale = [0.9, 1.1]
        initial_joint_pos_offset = [-0.08, 0.08]
        push_robots = False
        push_interval_s = 10
        max_push_vel_xy = 0.5
        delay = use_random
        max_delay_timesteps = 5

    class curriculum:
        pull_force = True
        force = GRH1_PULS_PULL_FORCE
        force_curriculum_height_source = "root"
        dof_vel_limit = 300
        base_vel_limit = 20
        threshold_height = 0.38
        no_orientation = False

    class sim:
        dt = 0.005
        substeps = 1
        gravity = [0.0, 0.0, -9.81]
        up_axis = 1

        class physx:
            num_threads = 10
            solver_type = 1
            num_position_iterations = 8
            num_velocity_iterations = 1
            contact_offset = 0.01
            rest_offset = 0.0
            bounce_threshold_velocity = 0.5
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**23
            default_buffer_size_multiplier = 5
            contact_collection = 2


class GRH1PulsCfgPPO(LeggedRobotCfgPPO):
    runner_class_name = "OnPolicyRunner"

    class policy:
        init_noise_std = 0.8
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256]

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        value_smoothness_coef = 0.1
        smoothness_upper_bound = 1.0
        smoothness_lower_bound = 0.1

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ""
        save_interval = 500
        experiment_name = "grh1_puls_ground"
        algorithm_class_name = "PPO"
        init_at_random_ep_len = True
        max_iterations = 12000


GRH1PulsCfgGround = GRH1PulsCfg
GRH1PulsCfgPPOGround = GRH1PulsCfgPPO
