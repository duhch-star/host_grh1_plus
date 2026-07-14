# GRH1-PULS 摔倒起身强化学习训练

> **项目**: HoST (Humanoid Standing-up Control) — GRH1-PULS 适配版
> **框架**: Isaac Lab 5.1 + RSL-RL (PPO)
> **任务**: 从仰卧姿态自主学习站立
> **最后更新**: 2026-07-09

---

## 目录

1. [项目背景](#1-项目背景)
2. [目录结构](#2-目录结构)
3. [GRH1-PULS 机器人](#3-grh1-puls-机器人)
4. [环境搭建](#4-环境搭建)
5. [训练流程总览](#5-训练流程总览)
6. [场景与动作空间](#6-场景与动作空间)
7. [观测空间](#7-观测空间)
8. [奖励系统（核心）](#8-奖励系统核心)
9. [终止条件](#9-终止条件)
10. [域随机化](#10-域随机化)
11. [Curriculum 课程学习](#11-curriculum-课程学习)
12. [PPO 训练参数](#12-ppo-训练参数)
13. [启动训练](#13-启动训练)
14. [参数速查表](#14-参数速查表)
15. [与原始 G1 的差异对照](#15-与原始-g1-的差异对照)
16. [常见问题与排查](#16-常见问题与排查)
17. [引用](#17-引用)

---

## 1. 项目背景

本项目基于 RSS 2025 论文 **[Learning Humanoid Standing-up Control across Diverse Postures](https://arxiv.org/abs/2502.08378)**（HoST），将其从 Unitree G1 机器人迁移至 **GRH1-PULS** 人形机器人，并使用 **Isaac Lab**（原 Isaac Gym 的下一代框架）重新实现。

### 原始 HoST 核心思想

HoST 的核心理念是让强化学习策略通过**辅助拉力（Pulling Force）** 在早期探索中发现站立动作，随后通过 **Curriculum 课程学习** 逐步移除拉力，使策略学会独立站立。其奖励设计的关键创新是 **Task Reward 使用乘积形式（Product Form）** 而非加法：

```
task_reward = orientation_reward × head_height_reward
```

这种设计强制策略必须**同时满足**身体朝向和高度两个目标——你不能通过牺牲身体朝向来换取更高得分，也无法通过保持良好的朝向却赖在地上来获得高分。

### 训练三阶段

训练被隐式地划分为三个阶段（通过 base 高度阈值区分）：

| 阶段 | 条件 | 含义 |
|------|------|------|
| Phase 1 | `base_height > 0.18m` (~35% 站高) | 机器人开始从地面抬升 |
| Phase 2 | `base_height > 0.18m` | Style reward 激活（约束动作风格） |
| Phase 3 | `base_height > 0.31m` (~70% 站高) | Target reward 激活（维持站立姿态） |

---

## 2. 目录结构

```
HoST/
├── README_GRH1.md                          # ← 本文档
├── CHECKLIST.md                            # 验证清单
├── PLAN.md                                 # 迁移计划（设计文档）
├── README.md                               # 原始 HoST README
│
├── resources/robots/grh1-puls/             # 机器人素材（从外部复制）
│   ├── urdf/grh1_puls.urdf                 # URDF 模型文件
│   └── meshes/                             # 25 个 STL 网格文件
│
├── isaac_lab/                              # Isaac Lab 版项目根目录
│   ├── __init__.py
│   ├── assets/
│   │   └── grh1_puls_standup.py            # 机器人 Articulation 配置（关节、刚度、初始姿态）
│   │
│   ├── common/                             # 从 robot_lab 复制并适配的公共基类
│   │   ├── base_env_cfg.py                 # 父类环境配置（LocomotionVelocityRoughEnvCfg）
│   │   └── mdp/                            # 通用 MDP 函数库
│   │       ├── __init__.py                 # 聚合 isaaclab + isaaclab_tasks + 本地实现
│   │       ├── rewards.py                  # 通用 reward 函数
│   │       ├── observations.py             # 通用 observation 函数
│   │       ├── events.py                   # 通用 domain rand 事件
│   │       ├── commands.py                 # 速度指令（起身任务未使用）
│   │       ├── curriculums.py              # curriculum 定义
│   │       └── utils.py                    # 工具函数
│   │
│   ├── tasks/standup/                      # 起身任务主目录
│   │   ├── standup_env_cfg.py              # 主配置类 StandupEnvCfg
│   │   ├── mdp/
│   │   │   ├── rewards.py                  # 起身奖励函数（30+ 项）
│   │   │   ├── observations.py             # 历史堆叠观测
│   │   │   ├── events.py                   # 辅助拉力 + 域随机化
│   │   │   └── terminations.py             # 终止条件
│   │   └── config/grh1_puls/
│   │       ├── flat_env_cfg.py             # 平地训练配置
│   │       └── rsl_rl_ppo_cfg.py           # （可选）独立 PPO 配置
│   │
│   └── scripts/
│       ├── train_standup.py                # 训练入口
│       ├── verify_pipeline.py              # 完整流水线验证
│       ├── verify_quick.py                 # 快速验证
│       └── check_mdp.py                    # mdp 命名空间检查
│
├── legged_gym/                             # 原始 Isaac Gym 版 G1/H1/Pi 训练代码
│   └── legged_gym/envs/base/host_ground.py # G1 原始 host_ground 参考实现
│
└── rsl_rl/                                 # PPO 算法库
```

### Import 依赖关系图

```
train_standup.py
  ├── isaac_lab.tasks.standup.config.grh1_puls.flat_env_cfg
  └── rsl_rl.runners.OnPolicyRunner          ← pip 包

flat_env_cfg.py
  └── isaac_lab.tasks.standup.standup_env_cfg

standup_env_cfg.py
  ├── isaac_lab.common.mdp                   ← HoST 内部
  ├── isaac_lab.tasks.standup.mdp.*          ← HoST 内部 (rewards/events/obs/terminations)
  ├── isaac_lab.assets.grh1_puls_standup     ← HoST 内部
  └── isaaclab.envs.ManagerBasedRLEnvCfg     ← pip 包

grh1_puls_standup.py
  └── isaaclab.assets.ArticulationCfg        ← pip 包

common/mdp/__init__.py
  ├── isaaclab.envs.mdp                      ← pip 包
  └── isaaclab_tasks.manager_based.*.mdp     ← pip 包
```

---

## 3. GRH1-PULS 机器人

### 3.1 基本参数

| 属性 | 值 |
|------|-----|
| 总高（站立） | ~0.44 m |
| 重量 | ~10 kg |
| 自由度 (DOF) | 17 |
| 腿部 DOF | 10 (每条腿 ×5) |
| 躯干 DOF | 1 (torsor_joint) |
| 手臂 DOF | 6 (每臂 ×3) |

### 3.2 关节列表

```
# 左腿 (5 DOF)
left_leg_pitch_joint     # 髋部俯仰（前后摆动，GRH1-PULS 的主髋关节）
left_leg_roll_joint      # 髋部横滚（左右摆动）
left_leg_yaw_joint       # 髋部偏航（旋转）
left_knee_joint          # 膝关节
left_feet_joint          # 踝关节（脚掌）

# 右腿 (5 DOF)
right_leg_pitch_joint
right_leg_roll_joint
right_leg_yaw_joint
right_knee_joint
right_feet_joint

# 躯干 (1 DOF)
torsor_joint             # 腰部扭转

# 左臂 (3 DOF)
left_arm_pitch_joint     # 肩部俯仰
left_arm_roll_joint      # 肩部横滚
left_elbow_pitch_joint   # 肘部

# 右臂 (3 DOF)
right_arm_pitch_joint
right_arm_roll_joint
right_elbow_pitch_joint
```

### 3.3 关键身体部件（Link）名称

| 部件 | Link 名称 | 用途 |
|------|-----------|------|
| 基座/骨盆 | `base_link` | 高度测量、"头部"替代（因无 keyframe_head）|
| 左脚 | `left_feet_link` | 脚部位移/高度测量 |
| 右脚 | `right_feet_link` | 脚部位移/高度测量 |
| 左膝 | `left_knee_link` | 胫骨朝向计算 |
| 右膝 | `right_knee_link` | 胫骨朝向计算 |
| 左髋 | `left_leg_roll_link` | 髋部位置参照 |
| 右髋 | `right_leg_roll_link` | 髋部位置参照 |
| 躯干 | `torsor_link` | 上身位置参照 |
| 左肩 | `left_arm_pitch_link` | 手臂位置参照 |
| 右肩 | `right_arm_pitch_link` | 手臂位置参照 |

### 3.4 执行器（Actuator）刚度配置

起身任务需要比常规行走更高的 PD 刚度，以确保能产生足够的力矩支撑身体：

| 执行器组 | 关节 | Stiffness (Kp) | Damping (Kd) | Effort Limit |
|----------|------|----------------|--------------|--------------|
| legs | leg_pitch, leg_roll, leg_yaw, knee | **60.0** | 4.0 | 17 Nm |
| ankles | feet | 40.0 | 2.0 | 17 Nm |
| torso | torsor | 60.0 | 4.0 | 17 Nm |
| arms | arm_pitch, arm_roll, elbow | 40.0 | 2.0 | 1.6 Nm |

> **对比走路配置**: 所有刚度从 25 提高到 40-60。膝关节是起身的核心动力来源，设置为最高刚度 60。这与原始 HoST 论文中的建议一致（"high stiffness for knee and hip joints"）。

### 3.5 镜像关节对（用于对称奖励）

```python
["left_leg_pitch_joint",  "right_leg_pitch_joint"]
["left_leg_roll_joint",   "right_leg_roll_joint"]
["left_leg_yaw_joint",    "right_leg_yaw_joint"]
["left_knee_joint",        "right_knee_joint"]
["left_feet_joint",        "right_feet_joint"]
["left_arm_pitch_joint",  "right_arm_pitch_joint"]
["left_arm_roll_joint",   "right_arm_roll_joint"]
["left_elbow_pitch_joint","right_elbow_pitch_joint"]
```

---

## 4. 环境搭建

### 4.1 系统要求

- NVIDIA GPU (RTX 4090 或更高推荐)
- Docker 已安装
- `isaac-lab-base:5.1` Docker 镜像

### 4.2 启动 Docker 容器

```bash
docker run -d --gpus all --name host-isaac-lab \
  -e ACCEPT_EULA=Y \
  -v /data/WorkSpace/RobotTrain/robot_lab/HoST:/workspace/HoST \
  isaac-lab-base:5.1 sleep infinity
```

### 4.3 进入容器并配置环境

```bash
docker exec -it host-isaac-lab bash

# 必须设置 PYTHONPATH（建议写入 ~/.bashrc）
NUMPY_PATH=/isaac-sim/extscache/omni.kit.pip_archive-0.0.0+69cbf6ad.lx64.cp311/pip_prebundle
export PYTHONPATH=/isaaclab/source/isaaclab:/isaaclab/source/isaaclab_tasks:/workspace/HoST:$NUMPY_PATH:$PYTHONPATH

cd /workspace/HoST
```

### 4.4 验证环境

```bash
# 基础环境
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import isaaclab; print(f'Isaac Lab: {isaaclab.__file__}')"
python -c "import rsl_rl; print(f'rsl_rl: {rsl_rl.__file__}')"

# HoST 模块
python -c "import isaac_lab; print('isaac_lab OK')"
python -c "import isaac_lab.common.mdp; print('mdp OK')"
python -c "from isaac_lab.assets.grh1_puls_standup import GRH1_PULS_STANDUP_CFG; print('asset OK')"
python -c "from isaac_lab.tasks.standup.standup_env_cfg import StandupEnvCfg; print('config OK')"
```

更完整的验证请运行：
```bash
python isaac_lab/scripts/verify_quick.py
```

---

## 5. 训练流程总览

```
┌──────────────────────────────────────────────────────────────┐
│                      训练主循环                               │
│                                                              │
│  1. Isaac Sim App 启动                                       │
│  2. 创建 4096 个并行环境（每个环境一个仰卧的 GRH1-PULS）         │
│  3. for iteration in 1..12000:                               │
│       for step in 1..1000:  (10s / 0.01s policy_dt)          │
│         a. Policy 推理 → 17 维 action                         │
│         b. action 转换为目标关节角度 (action * 0.3 + default)   │
│         c. PD 控制器 → 关节力矩                                │
│         d. 施加辅助拉力 (base_link +Z 方向, 初始 60N)          │
│         e. 物理仿真 2 步 (每步 0.005s)                         │
│         f. 计算 reward (task + regu + style + target)         │
│         g. 检查 termination                                  │
│         h. 若终止 → reset 环境，更新 curriculum                │
│       end                                                     │
│       收集 rollout → PPO update                               │
│     end                                                       │
│  4. 每 500 iterations 保存 checkpoint                         │
└──────────────────────────────────────────────────────────────┘
```

### 关键时序

| 参数 | 值 | 说明 |
|------|-----|------|
| 物理仿真 dt | 0.005 s | 200 Hz 物理步进 |
| decimation | 2 | 每 2 步物理仿真执行 1 次策略推理 |
| 策略频率 | 100 Hz | 200 Hz / 2 = 100 Hz |
| Episode 时长 | 10 s | 每个 episode 1000 步策略 |
| 并行环境数 | 4096 | 每个 iteration 约 4M 步经验 |

---

## 6. 场景与动作空间

### 6.1 场景配置

- **地形**: 平地（`terrain_type="plane"`），无高度场
- **地面物理**: 静摩擦 0.8, 动摩擦 0.7, 恢复系数 0.3
- **重力**: (0, 0, -9.81) m/s²
- **PhysX**: TGS 解算器, 8 次位置迭代, 1 次速度迭代

### 6.2 初始姿态（仰卧/Supine）

```python
pos = (0.0, 0.0, 0.15)          # base 离地 15cm
rot = (0.0, -1.0, 0.0, 1.0)     # 绕 Y 轴转 180°（面朝上）
joint_pos = {所有关节: 0.0}       # 伸直平躺
# 例外: 肘关节 0.8 rad（微弯曲，防止手臂卡住）
```

机器人仰面朝天躺在地上，双腿伸直，手臂微弯。基座中心离地约 15cm（考虑到关节和连杆的实际姿态，背部/臀部会接触地面）。

### 6.3 动作空间

- **类型**: Joint Position (位置控制)
- **维度**: 17（全部关节）
- **Scale**: 0.3
- **公式**: `target_joint_pos = default_joint_pos + action * 0.3`
- **裁剪**: action ∈ [-100, 100]（足够宽松，实际由 scale 限制）

> **设计说明**: action scale 固定为 0.3（G1 从 1.0 开始，curriculum 降到 0.25）。0.3 对应每个关节最大约 ±0.3 rad 的偏移，对起身任务足够灵活动不至于过于激进。

---

## 7. 观测空间

### 7.1 Policy 观测（Actor 输入）

**历史堆叠模式**（与原始 HoST 一致）：每个单步观测 = 57 维，堆叠 6 帧 → **342 维**

```
单步观测结构 (57 dims):
┌─────────────────────┬──────┬──────────┬──────────────────────┐
│ 组件                 │ 维度  │ Scale     │ 说明                  │
├─────────────────────┼──────┼──────────┼──────────────────────┤
│ base_ang_vel        │  3   │ ×0.25    │ 基座角速度（自身坐标系）│
│ projected_gravity   │  3   │ ×1.0     │ 投影重力方向            │
│ joint_pos (17 DOF)  │ 17   │ ×1.0     │ 关节位置（绝对角度）    │
│ joint_vel (17 DOF)  │ 17   │ ×0.05    │ 关节速度               │
│ last_action         │ 17   │ ×1.0     │ 上一步动作              │
├─────────────────────┼──────┼──────────┼──────────────────────┤
│ 合计                 │ 57   │          │                        │
└─────────────────────┴──────┴──────────┴──────────────────────┘

6 帧历史堆叠: 57 × 6 = 342 维
```

> **注意**: 起身任务无速度指令（command），与行走任务不同。观测中不包含 command 分量。

### 7.2 Critic 观测（特权信息）

Critic 使用单帧观测（无历史堆叠），且**不加噪声（enable_corruption=False）**：

| 组件 | 维度 | 说明 |
|------|------|------|
| base_ang_vel | 3 | 基座角速度 |
| projected_gravity | 3 | 投影重力 |
| joint_pos_rel | 17 | 关节相对位置 |
| joint_vel_rel | 17 | 关节相对速度 |
| last_action | 17 | 上一步动作 |
| **合计** | **57** | |

Actor 和 Critic 的单帧维度相同（57），但 Actor 多了 6 帧历史堆叠。

---

## 8. 奖励系统（核心）

奖励分为 **4 组**，采用不同的组合方式：

```
Total Reward = 2.5 × task_product
             + 0.1 × sum(regu_terms)
             + 1.0 × sum(style_terms)
             + 1.0 × sum(target_terms)
```

### 8.1 Task 组 — 乘积形式（Product Form）

这是 HoST 的核心创新。两个 task reward **相乘**而非相加：

```
task_product = orientation_reward × head_height_reward
```

| Reward 项 | 函数 | 公式 | 权重 |
|-----------|------|------|------|
| `task_product` | `task_product_reward` | ori × hh | 2.5 |

**其中**:
- `orientation_reward = tolerance(-proj_gravity_z, [0.99, inf], margin=1.0, sigma=0.05)`
  - 当身体直立时 (-proj_gravity_z ≈ 1.0) → reward ≈ 1.0
  - 躺平时 (-proj_gravity_z ≈ 0.0) → reward ≈ 0.0

- `head_height_reward = tolerance(base_z - feet_z_mean, [0.52, inf], margin=0.52, sigma=0.1)`
  - base 高于脚 0.52m 时 → reward ≈ 1.0
  - 躺平时 → reward ≈ 0.0

**乘积形式的关键特性**: 如果机器人身体朝向很好但高度很低（如趴着），ori≈1.0 但 hh≈0.0 → task_product≈0.0。如果高度很好但朝向错误（如倒立），hh≈1.0 但 ori≈0.0 → task_product≈0.0。只有**同时满足**两个条件才能获得高 task reward。

### 8.2 Regu 组 — 正则化惩罚

全部为**负值**（惩罚），权重极小（缩小约 100-1000 倍后加到总 reward）：

| Reward 项 | 函数 | 说明 | 权重 |
|-----------|------|------|------|
| `dof_acc` | `joint_acc_l2` | 关节加速度 L2 范数 | -2.5×10⁻⁷ |
| `action_rate` | `action_rate_l2` | 动作变化率 | -1×10⁻² |
| `joint_torques` | `joint_torques_l2` | 关节力矩 L2 范数 | -2.5×10⁻⁶ |
| `joint_power` | `joint_power_penalty` | 关节功率 = \|τ × ω\| | -2.5×10⁻⁵ |
| `dof_vel` | `joint_vel_l2` | 关节速度 L2 范数 | -1×10⁻³ |
| `dof_pos_limits` | `dof_pos_limits_penalty` | 关节超限惩罚（软限位 90%） | **-100.0** |
| `dof_vel_limits` | `dof_vel_limits_penalty` | 关节速度超限 | -1.0 |

> **注意**: `dof_pos_limits` 的权重 -100.0 非常高（远大于其他 regu 项），这是因为关节超出物理限位会导致仿真不稳定，必须严厉制止。

### 8.3 Style 组 — 动作风格约束

约束站立过程中的动作质量和风格，权重统一为 1.0：

| Reward 项 | 类型 | 说明 | 权重 |
|-----------|------|------|------|
| `waist_deviation` | 惩罚 | 腰部扭转 > 1.4 rad | -10.0 |
| `hip_yaw_deviation` | 惩罚 | 腿偏航 > 0.1 rad（默认值，极敏感） | -10.0 |
| `hip_roll_deviation` | 惩罚 | 腿横滚超限 (>1.4 / >0.9) | -10.0 |
| `hip_pitch_deviation` | 惩罚 | 腿俯仰超限 (>2.2 / >0.5) | -10.0 |
| `knee_deviation` | 惩罚 | 膝超限 (>2.85 或 <-0.06) | -0.25 |
| `shoulder_roll_deviation` | 惩罚 | 肩部不对称 | -2.5 |
| `shank_orientation` | **奖励** | 胫骨（膝→脚）接近垂直（仅在 Phase 1+） | 10.0 |
| `ground_parallel` | **奖励** | 双脚平行着地（高度差方差 < 0.05） | 10.0 |
| `feet_distance` | 惩罚 | 双脚间距 > 0.4 m | -10.0 |
| `left_foot_displacement` | **奖励** | 左脚保持初始位置（仅在 Phase 3） | 2.5 |
| `right_foot_displacement` | **奖励** | 右脚保持初始位置（仅在 Phase 3） | 2.5 |
| `style_ang_vel_xy` | **奖励** | 低角速度 XY（仅在 Phase 1+） | 1.0 |

**Style 奖励的阶段门控**:
- `shank_orientation` 和 `style_ang_vel_xy`: 仅在 `base_height > 0.18m`（Phase 1/2）时激活
- `foot_displacement`: 仅在 `base_height > 0.31m`（Phase 3）时激活

### 8.4 Target 组 — 站立后维持

仅在 Phase 3（`base_height > 0.31m`，约 70% 站高）激活，鼓励机器人维持稳定的站立姿态：

| Reward 项 | 说明 | 公式 | 权重 |
|-----------|------|------|------|
| `target_ang_vel_xy` | 低角速度 XY | `exp(‖ω_xy‖² × -2.0) × gate` | 10.0 |
| `target_lin_vel_xy` | 低线速度 XY | `exp(‖v_xy‖² × -5.0) × gate` | 10.0 |
| `target_base_height` | 基座保持 0.44m | `exp(\|h-0.44\| × -20.0) × gate` | 10.0 |
| `target_orientation` | 保持直立 | `exp(‖proj_xy‖² × -5.0) × gate` | 10.0 |
| `target_upper_dof_pos` | 上半身关节回默认位 | `exp(mse × -0.1) × gate` | 10.0 |
| `target_feet_height_var` | 双脚等高 | `exp(\|Δz\| × -2.0) × gate` | 2.5 |

### 8.5 奖励设计原理

```
阶段演化示意:

Episode 开始:
  task_product = 0.0 (躺着)
  regu 惩罚 = 小（零动作）
  style 奖励 = 无（未进入 Phase 1）
  target 奖励 = 无（未进入 Phase 3）
  → total ≈ 0

早期探索 (靠拉力拉起):
  task_product = 0~0.3 (身体开始倾斜)
  regu 惩罚 = 中等
  style 奖励 = 激活！
  target 奖励 = 无 (base < 0.31m)
  → total ≈ 0.5~2

成功站立:
  task_product = 0.8~0.95 (直立且够高)
  regu 惩罚 = 小（稳定姿态）
  style 奖励 = 部分激活
  target 奖励 = 全部激活！
  → total ≈ 3~5
```

---

## 9. 终止条件

| 条件 | 函数 | 参数 | 说明 |
|------|------|------|------|
| 超时 | `time_out` | — | Episode 达到 10s 自动终止 |
| ~~非法接触~~ | ~~`illegal_contact`~~ | ~~threshold=1.0N~~ | **已禁用**（需要 ContactSensor） |
| 关节速度超限 | `dof_vel_violation` | vel_limit=300 rad/s | 任意关节速度超过 300 rad/s |
| 基座速度超限 | `base_vel_violation` | vel_limit=20 m/s | 基座线速度超过 20 m/s |

> **重要**: `illegal_contact` 在当前版本中**已禁用**。这是因为该功能依赖于 `ContactSensor`，而 contact sensor 在 Isaac Lab 5.1 中的配置需要额外验证。原始 G1 中也没有使用接触终止（`terminate_after_contacts_on = []`），所以当前行为与原始设计一致。

---

## 10. 域随机化

域随机化在训练启动时（`mode="startup"`）或每次 reset（`mode="reset"`）时施加，增强策略的泛化能力：

| 事件 | 时机 | 说明 | 范围 |
|------|------|------|------|
| `randomize_joint_positions` | reset | 关节初始位置随机扰动 | scale [0.9, 1.1], offset [-0.1, 0.1] |
| `randomize_base_mass` | startup | base_link 质量随机化 | -2 ~ +5 kg |
| `randomize_friction` | startup | 地面摩擦系数随机化 | 静摩擦 [0.1, 1.0], 动摩擦 [0.1, 1.0] |
| `randomize_kp_kd` | startup | PD 增益随机化 | stiffness [0.85, 1.15], damping [0.85, 1.15] |
| `randomize_motor_strength` | startup | 电机力矩缩放 | [0.9, 1.1] |

### 与 G1 原始域随机化的对比

G1 原始代码中有但当前 GRH1-PULS 版本**缺少**的域随机化：
- `randomize_link_mass`（各连杆质量随机 0.8~1.2x）
- `randomize_com_displacement`（质心偏移 ±3cm）
- `randomize_actuation_offset`（力矩偏移）
- `randomize_restitution`（恢复系数随机化）
- Delay（动作延迟随机）

> 这些缺失的域随机化可能影响 sim-to-real 迁移效果。建议后续根据硬件部署效果决定是否添加。

---

## 11. Curriculum 课程学习

### 11.1 辅助拉力（Pulling Force）

这是 HoST 最关键的训练技巧。在训练初期，给 `base_link` 施加一个向上的辅助拉力（+Z 方向），帮助机器人"发现"站立的可能性。随着策略进步，通过 Curriculum 逐步减小拉力。

| 参数 | 值 | 说明 |
|------|-----|------|
| 初始拉力 | **60 N** | ~60% 机器人重力（10kg × 9.81 ≈ 98N） |
| 施加方式 | 每步持续 | 2 个 sim step (0.01s) 施加一次 |
| 施加位置 | `base_link` | 基座中心 +Z 方向 |
| 方向门控 | `proj_gravity_z < -0.8` | 仅在身体未完全直立时施加（避免干扰站立） |

### 11.2 力衰减 Curriculum

```python
# 伪代码
if mean(base_link_z) > threshold_height (0.38m):
    force = max(0, force - 20)  # 每次减 20N
    # G1 原版额外减少 action_scale:
    # action_scale = max(0.25, action_scale - 0.02)
```

| 参数 | 值 | 说明 |
|------|-----|------|
| `threshold_height` | **0.38 m** | base 高度超过此阈值时触发衰减（约 86% 站高） |
| `force_reduction` | **20 N** | 每次触发减少的量 |
| `min_force` | **0 N** | 拉力下限（训练最终目标：零拉力站立） |

### 11.3 训练过程中的 Curriculum 变化

```
早期 (0-2000 iters):
  force = 60N, 机器人依赖拉力抬升身体
  task_reward 低 (0.1~0.3)

中期 (2000-6000 iters):
  force 逐渐降低 60→20N
  策略开始学习主动发力
  task_reward 上升 (0.4~0.7)

后期 (6000-12000 iters):
  force → 0N, 完全自主站立
  task_reward → 0.8~0.95
  target_reward 激活并持续提供信号
```

---

## 12. PPO 训练参数

训练使用 RSL-RL 库的 PPO 实现（OnPolicyRunner），参数参照原始 HoST 的 G1 配置：

```python
# Runner
experiment_name = "grh1_puls_standup"
max_iterations  = 12000
save_interval   = 500          # 每 500 iters 保存 checkpoint
init_at_random_ep_len = True   # 初始 episode 长度随机化

# Policy Network
actor_hidden_dims  = [512, 256, 128]
critic_hidden_dims = [512, 256]
activation         = "elu"
init_noise_std     = 0.8        # 初始探索噪声

# Algorithm
learning_rate       = 1.0e-3
gamma               = 0.99
lam                 = 0.95        # GAE lambda
entropy_coef        = 0.01        # 熵正则化系数
clip_param          = 0.2         # PPO clip range
num_learning_epochs = 5
num_mini_batches    = 4
max_grad_norm       = 1.0
desired_kl          = 0.01       # 自适应 LR 的目标 KL
schedule            = "adaptive"  # 自适应学习率

# Value Smoothness (减少价值函数震荡)
value_smoothness_coef  = 0.1
smoothness_upper_bound = 1.0
smoothness_lower_bound = 0.1
```

---

## 13. 启动训练

### 13.1 基础训练命令

```bash
# 进入容器
docker exec -it host-isaac-lab bash
cd /workspace/HoST/isaac_lab

# 启动训练（headless 模式）
python scripts/train_standup.py --headless

# 完整训练（4096 环境，12000 iterations）
python scripts/train_standup.py --headless --num_envs 4096
```

### 13.2 自定义参数

```bash
# 小规模测试（256 环境，5 iterations 验证 pipeline）
python scripts/train_standup.py --headless --num_envs 256 --max_iterations 5

# 指定随机种子
python scripts/train_standup.py --headless --seed 42

# 查看完整参数
python scripts/train_standup.py --help
```

### 13.3 训练产出

```
logs/grh1_puls_standup/
├── <date_time>/
│   ├── model_<iteration>.pt     # PPO checkpoint（每 500 iters）
│   ├── params.json              # 配置参数备份
│   └── logs.json                # TensorBoard 兼容的日志
```

---

## 14. 参数速查表

### 14.1 高度参数（GRH1-PULS 全部相对于 G1 按比例缩放）

| 参数 | G1 值 | GRH1-PULS 值 | 比例 | 说明 |
|------|-------|-------------|------|------|
| `base_height_target` | 0.75m | **0.44m** | ~59% | 站立时 base 期望高度 |
| `target_head_height` | 1.0m | **0.52m** | ~52% | task reward 中的"头部"（=base）相对脚高度目标 |
| `phase1/phase2_height` | 0.45m | **0.18m** | ~40% | Style 奖励激活阈值 |
| `phase3_height` | 0.65m | **0.31m** | ~48% | Target 奖励激活阈值 |
| `threshold_height` | 0.9m | **0.38m** | ~42% | Curriculum 力衰减阈值 |
| 站立总高 | ~1.3m | **~0.44m** | ~34% | 机器人实际站立高度 |

### 14.2 力与动作参数

| 参数 | G1 值 | GRH1-PULS 值 | 说明 |
|------|-------|-------------|------|
| `pulling_force` | 100N×2=200N 有效 | **60N** | 约 60% 重力（GRH1-PULS ~10kg） |
| `action_scale` | 1.0→0.25 (curriculum) | **0.3 固定** | 动作缩放因子 |
| `decimation` | 4 | **2** | 每 2 步物理 = 1 次策略推理 |
| `policy_freq` | 50Hz | **100Hz** | 策略推理频率 |
| `episode_length` | 10s | **10s** | 不变 |

### 14.3 关节刚度

| 关节组 | G1 | GRH1-PULS |
|--------|-----|-----------|
| Hip | 150 | — |
| Hip (leg_pitch/roll/yaw) | — | **60** |
| Knee | 200 | **60** |
| Ankle | 40 | **40** |
| Shoulder | 100 | — |
| Arm (pitch/roll/elbow) | — | **40** |
| Elbow | 100 | — |
| Waist/Torso | 100 | **60** |
| Wrist | 100 | — |

### 14.4 终止与安全

| 参数 | 值 | 说明 |
|------|-----|------|
| `dof_vel_limit` | 300 rad/s | 关节速度终止阈值 |
| `base_vel_limit` | 20 m/s | 基座速度终止阈值 |
| `episode_length_s` | 10 s | 超时自动终止 |

---

## 15. 与原始 G1 的差异对照

### 15.1 机器人差异

| 属性 | G1 (原始 HoST) | GRH1-PULS (本项目) |
|------|---------------|-------------------|
| DOF | 23 | **17** |
| 站立高度 | ~1.3m | **~0.44m** |
| 重量 | ~30kg | **~10kg** |
| 髋关节顺序 | yaw→roll→pitch | **pitch→roll→yaw** |
| 躯干名 | `torso_link` (+`pelvis`) | **`torsor_link`** |
| 脚名 | `left/right_ankle_pitch_link` | **`left/right_feet_link`** |
| 头部 keyframe | `keyframe_head`（虚拟连杆） | **无**（使用 `base_link` 代替） |
| 躯干数量 | 2（含虚拟 pelvis） | **1**（仅 base_link） |
| 拉力翻倍 | 是（2×100N=200N有效） | **否**（60N 仅施加在 base_link 上） |

### 15.2 框架差异

| 特性 | 原始 HoST (Isaac Gym) | 本项目 (Isaac Lab) |
|------|----------------------|---------------------|
| 物理引擎 API | Isaac Gym (`gym.*`) | Isaac Lab (`isaaclab.*`) |
| 配置风格 | 嵌套类（`LeggedRobotCfg`） | `@configclass` 装饰器 |
| Reward 实现 | 类方法（`self._reward_*`） | 独立函数 (`def *_reward(env, ...)`) |
| PPO 库 | 内嵌 `rsl_rl` | pip `rsl_rl` |
| 域随机化 | 手动在 `reset_idx` 中实现 | EventTerm 管理器 |

### 15.3 已知的设计差异（非 Bug，需注意）

| 差异项 | 说明 |
|--------|------|
| **无 unactuated timesteps** | G1 前 30 步无动作让机器人自然躺下。GRH1-PULS 直接从仰卧初始姿态开始执行动作。 |
| **无 action_scale curriculum** | G1 的 action_scale 从 1.0 逐渐降到 0.25。GRH1-PULS 固定为 0.3。 |
| **无 smoothness penalty** | G1 有 `regu_smoothness = -0.01` 二阶平滑罚分。GRH1-PULS 中此函数已定义但未注册使用。 |
| **无 termination_penalty** | G1 有全局 -1.0 终止惩罚。GRH1-PULS 中此函数已定义但未注册使用。 |
| **"头"高使用 base_link** | 因 URDF 无 `keyframe_head` 虚拟连杆，`head_height_reward` 实际测量 base 到脚的距离而非真正的头部高度。 |
| **无 contact penalty** | G1 中非脚部接触给予负奖励但不终止（`terminate_after_contacts_on=[]`）。GRH1-PULS 中 contact 相关全部禁用。 |

---

## 16. 常见问题与排查

### 16.1 环境问题

| 错误 | 原因 | 解决 |
|------|------|------|
| `ModuleNotFoundError: isaaclab_tasks` | 容器中此包未单独安装 | 需确保 `PYTHONPATH` 包含 `/isaaclab/source/isaaclab_tasks` |
| `ModuleNotFoundError: isaac_lab` | PYTHONPATH 未设置 | `export PYTHONPATH=/workspace/HoST:$PYTHONPATH` |
| `ImportError: numpy` | numpy 路径缺失 | 添加 `NUMPY_PATH` 到 PYTHONPATH（见 §4.3） |
| 容器无网络 | isaac-lab-base:5.1 默认无网络 | 所有依赖必须预装，不能使用 `pip install` |
| GPU OOM | num_envs 过大 | 降低 `--num_envs` 从 4096 到 2048 或 1024 |

### 16.2 训练问题

| 症状 | 可能原因 | 排查方向 |
|------|---------|---------|
| 训练不收敛 | Reward 权重不当 | 尝试提高 `task_product` 权重到 3.0-5.0 |
| 机器人站不起来 | 拉力太小 | 提高初始 force 到 80-100N |
| 动作过于抖动 | action_scale 太大 / 缺少平滑罚分 | 降低 action_scale 到 0.2，考虑启用 smoothness_penalty |
| 站立后倒下 | Target reward 权重不足 | 提高 target 组权重 |
| 关节超限频繁 | 默认关节角度不合适 | 调整 `init_state.joint_pos` 初始值 |
| 拉力 API 报错 | `set_external_force_and_torque` 名称不匹配 | 检查 Isaac Lab 5.1 中 Articulation 的实际 API 名称 |

### 16.3 API 兼容性检查

在正式开始训练前，建议运行：

```bash
# 检查 MDP 命名空间
python isaac_lab/scripts/check_mdp.py

# 检查关键 API（拉力、Event 模式）
python -c "
from isaaclab.assets import Articulation
force_attrs = [x for x in dir(Articulation) if 'force' in x.lower()]
print('Force APIs:', force_attrs)
print('set_external_force_torque:', hasattr(Articulation, 'set_external_force_torque'))
print('set_external_force_and_torque:', hasattr(Articulation, 'set_external_force_and_torque'))
"
```

### 16.4 调参建议

基于原始 HoST README 中的 Tips：

1. **膝关节和髋关节刚度**: 如果 sim-to-real 部署时发现站立不稳定，将 Kp 提高到仿真的 1.3x-1.5x
2. **Action Rescaler**: 0.3 通常已足够，但如果在硬件上动作过于抖动，可略微降低到 0.25
3. **碰撞模型**: 确保 URDF 中踝关节的碰撞模型使用离散点近似（而非完整 mesh），否则 sim-to-real gap 会很大
4. **Style 奖励权重**: 对于轻型机器人（如 GRH1-PULS），可适当提高 style 奖励的权重来约束动作风格
5. **拉力条件**: 如果机器人学会"作弊"（利用拉力而非自主发力），尝试移除基座朝向条件（`upright_gate`）

---

## 17. 引用

### 原始 HoST 论文

```bibtex
@article{huang2025learning,
  title={Learning Humanoid Standing-up Control across Diverse Postures},
  author={Huang, Tao and Ren, Junli and Wang, Huayi and Wang, Zirui and
          Ben, Qingwei and Wen, Muning and Chen, Xiao and Li, Jianan and Pang, Jiangmiao},
  journal={arXiv preprint arXiv:2502.08378},
  year={2025}
}
```

### 相关链接

- HoST 项目主页: [https://taohuang13.github.io/humanoid-standingup.github.io/](https://taohuang13.github.io/humanoid-standingup.github.io/)
- 原始代码仓库: [https://github.com/OpenRobotLab/HoST](https://github.com/OpenRobotLab/HoST)
- Isaac Lab: [https://github.com/isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab)
- RSL-RL: [https://github.com/leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- 论文 PDF: [https://arxiv.org/abs/2502.08378](https://arxiv.org/abs/2502.08378)

### 本项目的关键参考文件

| 文件 | 作用 |
|------|------|
| `PLAN.md` | 详细迁移设计文档 |
| `CHECKLIST.md` | 环境验证清单和已修复问题列表 |
| `legged_gym/legged_gym/envs/base/host_ground.py` | G1 原始训练代码（参考） |
| `legged_gym/legged_gym/envs/g1/g1_config_ground.py` | G1 原始配置（参考） |
