# GRH1-PULS Isaac Gym 摔倒起身强化学习训练说明

本文档记录 HoST 原始 Unitree G1 起身任务迁移到 GRH1-PULS 后的 Isaac Gym 训练链路、机器人关节配置、控制参数、奖励惩罚机制、curriculum 策略和已完成的验证结果。

## 1. 任务入口

新增训练任务名：

```bash
grh1_puls_ground
```

正式训练命令：

```bash
docker exec -it host-grh1 bash
cd /workspace/HoST
PYTHONPATH=/workspace/HoST/legged_gym:/workspace/HoST/rsl_rl \
python legged_gym/legged_gym/scripts/train.py \
  --task grh1_puls_ground \
  --run_name grh1_puls_standup \
  --num_envs 4096 \
  --max_iterations 12000 \
  --headless \
  --sim_device cuda:0 \
  --rl_device cuda:0
```

核心文件：

| 文件 | 作用 |
|---|---|
| `legged_gym/legged_gym/envs/grh1_puls/grh1_puls_config_ground.py` | GRH1-PULS 起身训练配置 |
| `legged_gym/legged_gym/envs/__init__.py` | 注册 `grh1_puls_ground` 任务 |
| `legged_gym/legged_gym/envs/base/host_ground.py` | HoST ground 环境与 reward 实现 |
| `legged_gym/resources/robots/grh1-puls/urdf/grh1_puls_standup.urdf` | 起身专用 URDF，带 keyframes 和足底点 |
| `tests/test_grh1_puls_isaacgym_config.py` | 配置和 URDF 静态验证 |

## 2. 机器人资源更替

原始 G1 任务使用：

```python
{LEGGED_GYM_ROOT_DIR}/resources/robots/g1/g1_23dof.urdf
```

GRH1-PULS 起身任务使用：

```python
{LEGGED_GYM_ROOT_DIR}/resources/robots/grh1-puls/urdf/grh1_puls_standup.urdf
```

`grh1_puls_standup.urdf` 在原 GRH1-PULS URDF 基础上新增了 HoST 需要的固定查询点：

| 新增 link | 用途 |
|---|---|
| `keyframe_head_link` | 用于 head height task reward |
| `keyframe_torso_link` | 保留躯干 keyframe 查询能力 |
| `keyframe_pelvis_link` | 保留 pelvis/base 查询能力 |
| `keyframe_left_knee_link`, `keyframe_right_knee_link` | 膝部姿态查询 |
| `keyframe_left_ankle_link`, `keyframe_right_ankle_link` | 踝/足部姿态查询 |
| `left_foot_front_link`, `left_foot_mid_link`, `left_foot_hind_link` | 左脚前/中/后足底点 |
| `right_foot_front_link`, `right_foot_mid_link`, `right_foot_hind_link` | 右脚前/中/后足底点 |

这些 link 均通过 `type="fixed"` 且 `dont_collapse="true"` 保留，避免 Isaac Gym 合并 fixed joints 后 reward 无法查询 body state。

## 3. 任务注册

在 `legged_gym/legged_gym/envs/__init__.py` 中新增：

```python
from legged_gym.envs.grh1_puls.grh1_puls_config_ground import GRH1PulsCfgGround
from legged_gym.envs.grh1_puls.grh1_puls_config_ground import GRH1PulsCfgPPOGround

task_registry.register(
    "grh1_puls_ground",
    LeggedRobotGround,
    GRH1PulsCfgGround(),
    GRH1PulsCfgPPOGround(),
)
```

环境类仍复用 HoST 原始 `LeggedRobotGround`，也就是 `base/host_ground.py`。

## 4. 动作空间与关节配置

GRH1-PULS 当前训练使用 17 个可控关节：

| 序号 | 关节名 | 部位 |
|---:|---|---|
| 1 | `left_leg_pitch_joint` | 左腿 pitch |
| 2 | `left_leg_roll_joint` | 左腿 roll |
| 3 | `left_leg_yaw_joint` | 左腿 yaw |
| 4 | `left_knee_joint` | 左膝 |
| 5 | `left_feet_joint` | 左脚 |
| 6 | `right_leg_pitch_joint` | 右腿 pitch |
| 7 | `right_leg_roll_joint` | 右腿 roll |
| 8 | `right_leg_yaw_joint` | 右腿 yaw |
| 9 | `right_knee_joint` | 右膝 |
| 10 | `right_feet_joint` | 右脚 |
| 11 | `torsor_joint` | 躯干/腰 |
| 12 | `left_arm_pitch_joint` | 左臂 pitch |
| 13 | `left_arm_roll_joint` | 左臂 roll |
| 14 | `left_elbow_pitch_joint` | 左肘 |
| 15 | `right_arm_pitch_joint` | 右臂 pitch |
| 16 | `right_arm_roll_joint` | 右臂 roll |
| 17 | `right_elbow_pitch_joint` | 右肘 |

动作空间：

```python
num_actions = 17
num_dofs = 17
action_scale = 0.3
```

HoST Isaac Gym 中动作含义为：

```python
joint_pos_target = current_dof_pos + action * action_scale
```

相比 G1 的初始 `action_scale=1.0`，GRH1-PULS 使用 `0.3`，目的是限制每步关节目标偏移，降低小扭矩机器人在起身探索早期出现剧烈动作或关节打限位的概率。

## 5. 初始姿态与目标姿态

初始 root state：

```python
pos = [0.0, 0.0, 0.16]
rot = [0.0, -1.0, 0.0, 1.0]
```

该姿态用于让机器人从仰卧/倒姿开始起身探索。

默认关节姿态 `default_joint_angles`：

| 关节 | 默认角 |
|---|---:|
| 所有腿部/脚部/躯干/肩部关节 | `0.0` |
| `left_elbow_pitch_joint` | `0.6` |
| `right_elbow_pitch_joint` | `0.6` |

站立后目标姿态 `target_joint_angles`：

| 关节 | 目标角 |
|---|---:|
| `left_knee_joint`, `right_knee_joint` | `0.25` |
| `left_feet_joint`, `right_feet_joint` | `-0.15` |
| `left_arm_roll_joint` | `0.20` |
| `right_arm_roll_joint` | `-0.20` |
| `left_elbow_pitch_joint`, `right_elbow_pitch_joint` | `0.4` |
| 其他关节 | `0.0` |

目标姿态主要由 post-task reward 中的 `target_target_upper_dof_pos` 约束上半身回归默认/目标姿态。

## 6. PD 控制参数

控制模式：

```python
control_type = "P"
decimation = 4
```

PD 刚度：

| 关节匹配关键字 | stiffness |
|---|---:|
| `leg_pitch` | 60 |
| `leg_roll` | 60 |
| `leg_yaw` | 45 |
| `knee` | 60 |
| `feet` | 40 |
| `torsor` | 60 |
| `arm_pitch` | 20 |
| `arm_roll` | 20 |
| `elbow` | 15 |

PD 阻尼：

| 关节匹配关键字 | damping |
|---|---:|
| `leg_pitch` | 4 |
| `leg_roll` | 4 |
| `leg_yaw` | 3 |
| `knee` | 4 |
| `feet` | 2 |
| `torsor` | 4 |
| `arm_pitch` | 1.5 |
| `arm_roll` | 1.5 |
| `elbow` | 1.0 |

GRH1-PULS 腿部/躯干 URDF effort 约为 `17 Nm`，手臂约为 `1.6 Nm`，因此 PD 参数明显低于 G1，避免策略依赖过高关节力矩。

## 7. 观测空间

单帧观测维度：

```python
num_one_step_observations = 58
```

组成：

| 观测项 | 维度 | scale |
|---|---:|---:|
| base angular velocity | 3 | `0.25` |
| projected gravity | 3 | `1.0` |
| joint position | 17 | `1.0` |
| joint velocity | 17 | `0.05` |
| previous action | 17 | `1.0` |
| action rescale | 1 | 带轻微随机扰动 |

历史堆叠：

```python
num_actor_history = 6
num_observations = 58 * 6 = 348
```

起身任务无速度 command，因此 observation 中不包含 locomotion command。

## 8. 地形与仿真参数

地形：

```python
mesh_type = "plane"
static_friction = 0.8
dynamic_friction = 0.7
restitution = 0.3
```

仿真：

```python
dt = 0.005
substeps = 1
gravity = [0.0, 0.0, -9.81]
solver_type = 1  # TGS
num_position_iterations = 8
num_velocity_iterations = 1
contact_offset = 0.01
rest_offset = 0.0
```

episode：

```python
episode_length_s = 10
unactuated_timesteps = 30
```

在前 `unactuated_timesteps` 内 action 会被屏蔽，用于让机器人先稳定落地/接触。

## 9. Reward 总体结构

GRH1-PULS 沿用 HoST 的四组 reward：

```python
reward_groups = ["task", "regu", "style", "target"]
reward_group_weights = [2.5, 0.1, 1, 1]
```

HoST 的关键设计是 task reward 采用乘积形式，而不是简单求和：

```python
task_reward = task_orientation * task_head_height * task_base_height
```

这意味着机器人必须同时满足“身体直立”、“头部相对脚底足够高”和“base/root 已经离地抬升”，不能只靠坐起上半身拿高分。

## 10. Task Reward

### 10.1 `task_orientation`

目标：身体方向接近直立。

公式：

```python
tolerance(-projected_gravity_z, [0.99, inf], margin=1.0, sigma=0.05)
```

当 `-projected_gravity_z` 接近 `1.0` 时，表示 base 坐标下重力方向符合直立姿态，reward 接近 1。

### 10.2 `task_head_height`

目标：头部 keyframe 相对双脚达到足够高度。

参数：

```python
target_head_height = 0.88
target_head_margin = 0.88
head_name = "keyframe_head"
foot_name = "feet_link"
```

公式近似：

```python
head_height = keyframe_head_z - mean(feet_z)
reward = tolerance(head_height, [0.88, inf], margin=0.88, sigma=0.1)
```

### 10.3 `task_base_height`

目标：base/root 必须抬到接近站立 pelvis 高度，避免上半身坐起但下半身仍躺地。

参数：

```python
target_base_height_task = 0.40
target_base_height_task_margin = 0.40
```

公式近似：

```python
reward = tolerance(root_z, [0.40, inf], margin=0.40, sigma=0.1)
```

## 11. Regularization 惩罚

Regularization 组权重整体再乘 `0.1`，用于抑制暴力动作和仿真不稳定。

| 项 | 权重 | 作用 |
|---|---:|---|
| `regu_dof_acc` | `-2.5e-7` | 惩罚关节加速度 |
| `regu_action_rate` | `-0.01` | 惩罚 action 一阶变化 |
| `regu_smoothness` | `-0.01` | 惩罚 action 二阶变化 |
| `regu_torques` | `-2.5e-6` | 惩罚关节力矩平方 |
| `regu_joint_power` | `-2.5e-5` | 惩罚 `abs(torque) * abs(dof_vel)` |
| `regu_dof_vel` | `-1e-3` | 惩罚关节速度 |
| `regu_joint_tracking_error` | `-0.00025` | 惩罚 PD 目标跟踪误差 |
| `regu_dof_pos_limits` | `-100.0` | 严厉惩罚越过 90% soft joint limit |
| `regu_dof_vel_limits` | `-1` | 惩罚接近速度限位 |

其中 `regu_dof_pos_limits = -100.0` 是高优先级安全项，防止策略通过打穿关节限位获得短期 reward。

## 12. Style Reward 与惩罚

Style 组用于塑造起身动作形态，避免策略采用过度扭转、劈叉、甩臂等不可迁移动作。

GRH1-PULS 专用 style 阈值：

```python
hip_yaw_limit = 0.085
hip_roll_limit_high = 1.0
hip_roll_limit_low = 0.85
knee_limit_high = 2.6
knee_limit_low = -0.08
shoulder_roll_left_min = -0.08
shoulder_roll_right_max = 0.08
feet_distance_threshold = 0.42
```

Style 项：

| 项 | 权重 | 机制 |
|---|---:|---|
| `style_waist_deviation` | `-10` | `abs(torsor_joint) > 1.4` 时惩罚 |
| `style_hip_yaw_deviation` | `-10` | 任一 `leg_yaw` 超过 `0.085 rad` 时惩罚 |
| `style_hip_roll_deviation` | `-10` | leg roll 超过 GRH1 专用阈值时惩罚 |
| `style_shoulder_roll_deviation` | `-2.5` | 肩 roll 方向异常时惩罚 |
| `style_left_foot_displacement` | `2.5` | 站起后奖励左脚接近 base 投影 |
| `style_right_foot_displacement` | `2.5` | 站起后奖励右脚接近 base 投影 |
| `style_knee_deviation` | `-0.25` | 膝角超过 `[−0.08, 2.6]` 逻辑范围时惩罚 |
| `style_shank_orientation` | `10` | 奖励小腿从脚到膝接近竖直 |
| `style_ground_parallel` | `20` | 奖励足底前/中/后点高度方差小 |
| `style_feet_distance` | `-10` | 双脚距离超过 `0.42m` 时惩罚 |
| `style_style_ang_vel_xy` | `1` | Phase1 后奖励 base xy 角速度低 |

阶段门控：

| 项 | 激活条件 |
|---|---|
| `style_shank_orientation` | `root_z > target_base_height_phase1 = 0.18` |
| `style_style_ang_vel_xy` | `root_z > target_base_height_phase1 = 0.18` |
| `style_left/right_foot_displacement` | `root_z > target_base_height_phase3 = 0.40` |

## 13. Target Reward

Target 组只在机器人接近站起后激活：

```python
target_base_height_phase3 = 0.40
```

| 项 | 权重 | 作用 |
|---|---:|---|
| `target_ang_vel_xy` | `10` | 站起后奖励 xy 角速度低 |
| `target_lin_vel_xy` | `10` | 站起后奖励 xy 线速度低，减少漂移 |
| `target_feet_height_var` | `2.5` | 站起后奖励左右脚高度接近 |
| `target_target_upper_dof_pos` | `10` | 站起后上半身回目标姿态 |
| `target_target_orientation` | `10` | 站起后保持直立 |
| `target_target_base_height` | `10` | 站起后 base 高度接近 `0.44m` |

`target_target_base_height` 公式近似：

```python
exp(abs(root_z - 0.44) * -20) * (root_z > 0.40)
```

## 14. Pulling Force Curriculum

GRH1-PULS 使用向上的辅助拉力帮助早期探索：

```python
pull_force = True
force = 65
threshold_height = 0.38
no_orientation = False
```

拉力施加在：

```python
base_name = "base_link"
payload_name = "base_link"
```

施加条件：

1. 超过未驱动初始阶段；
2. `no_orientation = False` 时，还要求 `projected_gravity[:, 2] < -0.8`；
3. 如果 episode 平均 head/base 高度超过 `threshold_height = 0.38`，则 curriculum 逐步降低拉力。

G1 原任务由于 `torso_link` 和 `keyframe_torso_link` 可能被同时匹配，存在实际拉力近似翻倍的情况；GRH1-PULS 改为明确使用 `base_link`，因此 `65N` 就是实际施加的初始量级。

## 15. Domain Randomization

| 项 | 范围 |
|---|---|
| actuation offset | `[-0.05, 0.05] * torque_limit` |
| motor strength | `[0.9, 1.1]` |
| payload mass | `[-1.0, 2.0] kg` |
| COM displacement | `[-0.02, 0.02]` |
| link mass scale | `[0.85, 1.15]` |
| friction | `[0.2, 1.0]` |
| restitution | `[0.0, 0.2]` |
| Kp scale | `[0.85, 1.15]` |
| Kd scale | `[0.85, 1.15]` |
| initial joint pos scale | `[0.9, 1.1]` |
| initial joint pos offset | `[-0.08, 0.08]` |
| action delay | 最大 `5` 个 timestep |

当前 `push_robots = False`，避免起身早期被外部扰动进一步放大探索难度。

## 16. 终止条件

沿用 HoST ground 环境：

| 条件 | 参数 |
|---|---|
| episode timeout | `10s` |
| dof velocity out | `dof_vel_limit = 300` |
| base velocity out | `base_vel_limit = 20` |
| contact termination | `terminate_after_contacts_on = []`，当前不启用非法接触终止 |

## 17. PPO 配置

Runner：

```python
runner_class_name = "OnPolicyRunner"
algorithm_class_name = "PPO"
experiment_name = "grh1_puls_ground"
max_iterations = 12000
save_interval = 500
init_at_random_ep_len = True
```

Policy：

```python
init_noise_std = 0.8
actor_hidden_dims = [512, 256, 128]
critic_hidden_dims = [512, 256]
```

Algorithm：

```python
entropy_coef = 0.01
value_smoothness_coef = 0.1
smoothness_upper_bound = 1.0
smoothness_lower_bound = 0.1
```

## 18. 全链路验证结果

已在 `host-g1` Docker 容器中完成验证。

运行时环境：

| 项 | 结果 |
|---|---|
| Python | `3.8.10` |
| Torch | `2.0.0+cu118` |
| Isaac Gym | 可导入 |
| GPU PhysX | 启动成功 |
| GPU Pipeline | enabled |
| Device count | `1` |

配置验证：

```text
test_grh1_puls_config_matches_17dof_observation_and_action_contract passed
test_grh1_puls_config_uses_robot_specific_standup_reward_thresholds passed
test_grh1_puls_standup_urdf_has_keyframes_and_expected_actuated_joints passed
test_grh1_puls_task_is_registered_for_training passed
```

任务注册验证：

```text
registered True
{LEGGED_GYM_ROOT_DIR}/resources/robots/grh1-puls/urdf/grh1_puls_standup.urdf
17 58 348
65 0.88 0.40
grh1_puls_ground
```

PPO 训练烟测：

```bash
PYTHONPATH=/workspace/HoST/legged_gym:/workspace/HoST/rsl_rl \
python legged_gym/legged_gym/scripts/train.py \
  --task grh1_puls_ground \
  --run_name smoke_grh1_puls_12it \
  --num_envs 16 \
  --max_iterations 12 \
  --headless \
  --sim_device cuda:0 \
  --rl_device cuda:0
```

结果：

```text
exit code 0
Learning iteration 11/12
Total timesteps: 9600
collection / learning 正常
task / regu / style reward 均出现非零统计
```

该验证说明 GRH1-PULS 的 Isaac Gym 起身任务已经完成从任务注册、URDF 加载、环境创建、PPO runner、step collection、reward 计算到 learning update 的全链路打通。

## 19. 后续训练与调参建议

当前配置已能启动 PPO 全链路训练，但“能站起来”仍需要完整长训练与 checkpoint 回放验证。建议流程：

1. 使用 `4096 envs, 12000 iterations` 跑完整训练；
2. 每 `500` iteration 保存 checkpoint；
3. 使用 play 脚本加载 checkpoint 观察起身成功率；
4. 如果早期动作过猛，优先降低 `action_scale` 到 `0.25` 或减小腿部 stiffness；
5. 如果长时间无法进入 Phase3，提高初始 `force` 到 `75N` 或暂时放宽 `hip_yaw_limit`；
6. 如果出现劈叉/腿部过开，提高 `style_feet_distance` 绝对权重或降低 `feet_distance_threshold`；
7. 如果膝关节频繁打限位，收紧 `knee_limit_high` 并观察 `regu_dof_pos_limits`；
8. 如果已能站起但晃动大，提高 `target_ang_vel_xy`、`target_lin_vel_xy` 或 `target_target_orientation` 权重。

## 20. 当前设计重点

本次迁移不是简单替换 URDF，而是完成以下关键适配：

1. G1 的 23 DOF 改为 GRH1-PULS 的 17 DOF；
2. 观测维度从 G1 的 456 改为 348；
3. action scale 从 G1 起始 1.0 改为 GRH1-PULS 的 0.3；
4. `torso_link` 硬编码改为配置化，GRH1-PULS 使用 `base_link`；
5. 为 GRH1-PULS 增加 HoST reward 需要的 keyframes 和足底点；
6. 针对 GRH1-PULS 小 yaw 限位与较小力矩，重设 style 惩罚阈值；
7. 保留 HoST 的 task product reward 与四 reward group 结构；
8. 通过 Isaac Gym Docker 环境完成 PPO 训练烟测。
