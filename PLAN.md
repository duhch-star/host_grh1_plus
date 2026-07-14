# PLAN: GRH1-PULS 摔倒起身训练 — Isaac Lab 迁移方案

## 目标

将 HoST 项目从 G1 机器人（Isaac Gym）改为 **GRH1-PULS 机器人（Isaac Lab）**，实现人形机器人从摔倒姿态自主站立。

---

## ⚠️ 边界规则

**所有新增/复制/修改的文件均在 `HoST/` 目录内进行。HoST 目录以外的任何文件只读不写。**

- 从外部复制需要的基类代码到 `HoST/isaac_lab/common/`，修改 import 路径使之成为 HoST 内的自包含模块
- 唯一的外部 `import` 目标：`isaaclab` pip 包（框架）、`rsl_rl` pip 包（算法）、标准 Python 库
- 机器人 URDF/meshes 从外部**复制**到 `HoST/resources/robots/grh1-puls/`，所有修改仅针对副本

---

## 第一部分：准备工作 — 复制素材到 HoST

### Step 1: 复制机器人素材

```bash
SRC=/data/WorkSpace/RobotTrain/robot_lab/source/robot_lab/data/Robots/grh1-puls
DST=/data/WorkSpace/RobotTrain/robot_lab/HoST/resources/robots/grh1-puls

mkdir -p $DST
cp -r $SRC/urdf   $DST/
cp -r $SRC/meshes $DST/
```

### Step 2: 复制基类代码到 HoST

将 robot_lab 项目中的通用基类和 MDP 函数复制到 HoST 内，成为一个自包含的公共模块。

```bash
# 在宿主机执行
ROBOT_LAB=/data/WorkSpace/RobotTrain/robot_lab/source/robot_lab/robot_lab
HOST_LAB=/data/WorkSpace/RobotTrain/robot_lab/HoST/isaac_lab

mkdir -p $HOST_LAB/common/mdp
mkdir -p $HOST_LAB/tasks/standup/mdp
mkdir -p $HOST_LAB/tasks/standup/config/grh1_puls
mkdir -p $HOST_LAB/scripts
mkdir -p $HOST_LAB/assets

# 复制通用 MDP 函数（reward/observation/event/command 等）
cp $ROBOT_LAB/tasks/manager_based/locomotion/velocity/mdp/rewards.py       $HOST_LAB/common/mdp/
cp $ROBOT_LAB/tasks/manager_based/locomotion/velocity/mdp/observations.py  $HOST_LAB/common/mdp/
cp $ROBOT_LAB/tasks/manager_based/locomotion/velocity/mdp/events.py        $HOST_LAB/common/mdp/
cp $ROBOT_LAB/tasks/manager_based/locomotion/velocity/mdp/commands.py      $HOST_LAB/common/mdp/
cp $ROBOT_LAB/tasks/manager_based/locomotion/velocity/mdp/curriculums.py   $HOST_LAB/common/mdp/
cp $ROBOT_LAB/tasks/manager_based/locomotion/velocity/mdp/utils.py         $HOST_LAB/common/mdp/

# 复制基础环境配置类（将作为 StandupEnvCfg 的父类）
cp $ROBOT_LAB/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py  $HOST_LAB/common/base_env_cfg.py
```

### Step 3: 修改复制后的文件 import 路径

复制到 HoST 内的文件，其 `import` 语句原本指向 `robot_lab.tasks...`，需要改为 `HoST/isaac_lab/common...` 内部路径。具体改动：

| 文件 | 原 import | 改为 | 原因 |
|------|----------|------|------|
| `common/base_env_cfg.py` | `import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp` | `import isaac_lab.common.mdp as mdp` | robot_lab 是外部项目，需要改为 HoST 内部路径 |
| `common/mdp/__init__.py` | `from isaaclab.envs.mdp import *` | **保持不变** | isaaclab 是 pip 包 ✅ |
| `common/mdp/__init__.py` | `from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *` | **保持不变** | isaaclab_tasks 是 pip 包（跟随 Isaac Lab 安装） ✅ |
| `common/mdp/__init__.py` | `from .rewards import *` 等 | 保持不变 | 同级相对导入，已在 HoST 内部 ✅ |
| 所有 `common/mdp/*.py` | 只 import isaaclab / torch 等 | **无需修改** | 它们不引用 robot_lab 外部项目 ✅ |

**总结：共需修改 2 个文件的 import（均为 `robot_lab.tasks...` → `isaac_lab.common...`）：**
1. `common/base_env_cfg.py` 第 29 行
2. `common/mdp/commands.py` 第 14 行

其余所有 import 都是 pip 包或 HoST 内部相对导入，无需改动。

### Step 4: GRH1-PULS 与 G1 的差异对照

| 属性 | G1 (HoST) | GRH1-PULS | 影响 |
|------|-----------|-----------|------|
| 自由度 | 23 | 17 | action 维度 23→17 |
| 腿部关节顺序 | hip_yaw → hip_roll → hip_pitch → knee → ankle_pitch → ankle_roll | leg_pitch → leg_roll → leg_yaw → knee → feet | **顺序不同** |
| 站立高度 | ~1.3m (target_head=1.0) | ~0.44m | 所有高度阈值缩小 |
| 机器人重量 | ~30kg | ~10kg | pulling force 和 stiffness 需要调整 |
| 躯干 link | `torso_link` | `base_link` | body 名称映射 |
| 脚 link | `left/right_ankle_pitch_link` | `left/right_feet_link` | body 名称映射 |

---

## 第二部分：HoST/isaac_lab 目录结构总览

```
HoST/
├── isaac_lab/                                  # 新建：Isaac Lab 版项目根目录
│   ├── __init__.py
│   │
│   ├── assets/                                 # 机器人资产配置
│   │   ├── __init__.py
│   │   └── grh1_puls_standup.py                # 新建：GRH1-PULS 起身任务 ArticulationCfg
│   │
│   ├── common/                                 # 从 robot_lab 复制并适配的公共基类
│   │   ├── __init__.py
│   │   ├── base_env_cfg.py                     # 复制：velocity_env_cfg.py（父类）
│   │   └── mdp/                                # 复制：通用 MDP 函数
│   │       ├── __init__.py                     #       复制自外部（isaaclab/isaaclab_tasks 引用保持不变）
│   │       ├── rewards.py                      #       通用 reward 函数
│   │       ├── observations.py                 #       通用 observation 函数
│   │       ├── events.py                       #       通用 domain rand 事件
│   │       ├── commands.py                     #       速度指令
│   │       ├── curriculums.py                  #       curriculum 定义
│   │       └── utils.py                        #       工具函数
│   │
│   ├── tasks/
│   │   ├── __init__.py
│   │   └── standup/                            # 新建：起身任务
│   │       ├── __init__.py
│   │       ├── standup_env_cfg.py              # 新建：主配置类
│   │       ├── mdp/                            # 新建：起身特有 MDP
│   │       │   ├── __init__.py
│   │       │   ├── rewards.py                  #       HoST 30+ reward 函数
│   │       │   ├── observations.py             #       HoST observation 配置
│   │       │   ├── events.py                   #       pulling force + domain rand
│   │       │   └── terminations.py             #       HoST 终止条件
│   │       └── config/
│   │           └── grh1_puls/
│   │               ├── __init__.py
│   │               ├── flat_env_cfg.py         # 新建：平地起身
│   │               └── rsl_rl_ppo_cfg.py       # 新建：PPO 训练参数
│   │
│   └── scripts/
│       └── train_standup.py                    # 新建：训练入口
│
└── resources/robots/grh1-puls/                 # 复制：机器人素材
    ├── urdf/
    │   └── grh1_puls.urdf
    └── meshes/
        ├── base_link.STL
        ├── left_leg_pitch_link.STL
        └── ... (25 个 STL 文件)
```

### 所有 import 关系图

```
┌─────────────────────────────────────────────────────────────┐
│ HoST/isaac_lab/ 内部（所有 import 在 HoST 内闭环）            │
│                                                             │
│  train_standup.py                                           │
│    ├── from isaac_lab.tasks.standup.config.grh1_puls        │
│    │     .flat_env_cfg import *                              │
│    └── from rsl_rl.runners import OnPolicyRunner  ←── pip   │
│                                                             │
│  flat_env_cfg.py                                            │
│    ├── from isaac_lab.tasks.standup.standup_env_cfg import * │
│    └── from isaac_lab.assets.grh1_puls_standup import *     │
│                                                             │
│  standup_env_cfg.py                                         │
│    ├── from isaac_lab.common.base_env_cfg import *          │
│    ├── from isaac_lab.common.mdp import *                   │
│    ├── from isaac_lab.tasks.standup.mdp import *            │
│    └── from isaaclab.envs import ManagerBasedRLEnvCfg ←─ pip│
│                                                             │
│  grh1_puls_standup.py                                       │
│    └── from isaaclab.assets import ArticulationCfg  ←── pip │
│                                                             │
│  common/mdp/*.py                                            │
│    └── from isaaclab.envs.mdp import *              ←── pip │
│                                                             │
│  common/base_env_cfg.py                                     │
│    ├── from isaac_lab.common.mdp import *                   │
│    └── from isaaclab.* import *                     ←── pip │
└─────────────────────────────────────────────────────────────┘
```

---

## 第三部分：逐个模块方案

### 3.1 机器人资产 — `isaac_lab/assets/grh1_puls_standup.py`

**新建文件。** 参照外部 `robot_lab/assets/grh1_puls.py` 的代码逻辑（只读参考），在此文件中独立编写起身任务专用的 `ArticulationCfg`。

0. **文件头部定义 HOST_ROOT 路径常量**（所有 HoST 内部文件统一使用）：
   ```python
   import os
   HOST_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
   # HOST_ROOT = /data/WorkSpace/RobotTrain/robot_lab/HoST
   ```

1. **URDF 路径指向 HoST 内副本**：
   ```python
   asset_path=f"{HOST_ROOT}/resources/robots/grh1-puls/urdf/grh1_puls.urdf"
   ```

2. **Actuator stiffness 调高** — 起身任务需要比走路更高的刚度：
   ```
   走路版:  全部 stiffness=25
   起身版:  膝 stiffness=100, 髋 pitch=80, 其他保持 25
   ```
   在新建文件中创建 `GRH1_PULS_STANDUP_CFG`，重新定义 `actuators` 字典。

3. **初始状态改为仰卧**（面朝上躺着）：
   ```python
   init_state=ArticulationCfg.InitialStateCfg(
       pos=(0.0, 0.0, 0.15),           # base 离地 ~15cm
       rot=(0.0, -1.0, 0.0, 1.0),      # 面朝上（绕 Y 轴转 180°）
       joint_pos={...}                  # 17 个关节默认角度
   )
   ```

4. **Keyframe 不需要修改 URDF** — 使用 `asset.data.body_link_pos_w` 按 body 名称索引即可获取各关键点位置做 reward 计算。

### 3.2 场景配置 — `isaac_lab/tasks/standup/standup_env_cfg.py`

**新建文件。** 继承 HoST 内的 `common/base_env_cfg.py` 中的 `LocomotionVelocityRoughEnvCfg`：

```python
from isaac_lab.common.base_env_cfg import LocomotionVelocityRoughEnvCfg
from isaac_lab.tasks.standup.mdp import rewards as standup_rewards
from isaac_lab.tasks.standup.mdp import events as standup_events
from isaac_lab.tasks.standup.mdp import terminations as standup_terminations

@configclass
class StandupEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 覆盖 robot
        self.scene.robot = GRH1_PULS_STANDUP_CFG.replace(...)

        # 覆盖 action（17 维，全部关节）
        self.actions.joint_pos.scale = 0.3
        self.actions.joint_pos.joint_names = GRH1_PULS_JOINTS

        # 覆盖 reward（使用 HoST 的 task/regu/style/target 四组）
        # ...

        # 覆盖 termination
        # ...
```

**关键参数（从 HoST Isaac Gym 移植）:**

| 配置项 | G1 值 | GRH1-PULS 建议值 | 说明 |
|--------|-------|-----------------|------|
| `decimation` | 4 | 2 | 100Hz policy |
| `episode_length_s` | 10 | 10 | 不变 |
| `base_height_target` | 0.75 | 0.44 | GRH1-PULS 站高 |
| `target_head_height` | 1.0 | 0.52 | base+8cm |
| `phase1/phase2_height` | 0.45 | 0.18 | 35% 站高 |
| `phase3_height` | 0.65 | 0.31 | 70% 站高 |
| `pulling_force_init` | 100N | 60N | ~60% 重力 |
| `force_curriculum_threshold` | 0.9 | 0.38 | 70% 站高 |

### 3.3 Reward 函数 — `isaac_lab/tasks/standup/mdp/rewards.py`

**新建文件。** 从 HoST `host_ground.py` 移植 30+ reward 函数，用 Isaac Lab 的函数式风格重写。

#### Task 组（乘积形式）

```python
# 文件头部 import
import torch
from isaaclab.utils.math import tolerance  # 与 HoST 原版相同的高斯 tolerance 函数
from isaaclab.managers import SceneEntityCfg

def orientation_reward(env, asset_cfg, threshold=0.99):
    """reward = tolerance(-proj_gravity_z, [threshold, inf])"""
    asset = env.scene[asset_cfg.name]
    return tolerance(-asset.data.projected_gravity_b[:, 2],
                     lower=threshold, upper=float('inf'),
                     margin=1.0, sigmas=0.05)

def head_height_reward(env, asset_cfg, head_name, foot_pattern,
                       target=0.52, margin=0.52):
    """reward = tolerance(head_z - feet_z_mean, [target, inf])"""
    asset = env.scene[asset_cfg.name]
    head_idx = asset.find_bodies(head_name)[0]
    foot_idxs = asset.find_bodies(foot_pattern)
    head_z = asset.data.body_link_pos_w[:, head_idx, 2]
    feet_z = asset.data.body_link_pos_w[:, foot_idxs, 2].mean(dim=-1)
    return tolerance(head_z - feet_z, lower=target, upper=float('inf'),
                     margin=margin, sigmas=0.1)
```

#### Regu/Style/Target 组

参照 [host_ground.py](legged_gym/legged_gym/envs/base/host_ground.py#L1064-L1227) 逐项实现，每项都是独立函数，通过 `RewardTermCfg` 注册。

### 3.4 Pulling Force — 外部力实现

**在 `isaac_lab/tasks/standup/mdp/events.py` 中新建。**

使用 Isaac Lab 的 `apply_external_force_torque` 机制：
- 每 step 给 `base_link` 施加 Z 轴向上的力
- 初始力 ≈ 60N（GRH1-PULS ~10kg × 9.81 × 60%）
- `CurriculumTermCfg` 管理：当 head_height > threshold 时逐步减小力的大小

```python
def apply_lifting_force(env, env_ids, asset_cfg, force_range):
    """给 base_link 施加向上的辅助拉力"""
    asset = env.scene[asset_cfg.name]
    forces = torch.zeros(env.num_envs, asset.num_bodies, 3, device=env.device)
    body_idx = asset.find_bodies(asset_cfg.body_names[0])[0]
    forces[:, body_idx, 2] = uniform(force_range[0], force_range[1], ...)
    asset.set_external_force_torque(forces, env_ids=env_ids)
```

### 3.5 Observation — 历史堆叠模式

使用 `common/mdp/observations.py` 中已有的 `history_stacked_obs`，配置 6 帧历史：

```python
self.observations.policy.history_stacked = ObsTerm(
    func=mdp.history_stacked_obs,
    params={
        "history_length": 6,
        "asset_cfg": SceneEntityCfg("robot", joint_names=GRH1_PULS_JOINTS),
        "command_name": None,  # 起身任务无速度指令
    }
)
```

### 3.6 训练流程

1. **Scene**: 平地 + GRH1-PULS 仰卧姿态
2. **Reset**: 关节角度随机扰动，pulling force 重置
3. **Step**: policy 输出 action → PD 控制 → 仿真 → 计算 reward（product-form task + additive regu/style/target）
4. **Curriculum**: head_height 达标 → force 减小 + action_scale 减小
5. **Termination**: 非脚部 body 接触地面或 episode 超时
6. **Success**: base_height > phase3, force=0, 持续站立

### 3.7 平地起身配置 — `isaac_lab/tasks/standup/config/grh1_puls/flat_env_cfg.py`

**新建文件。** 继承 `StandupEnvCfg`，覆盖为平地训练：

```python
from isaaclab.utils import configclass
from isaac_lab.tasks.standup.standup_env_cfg import StandupEnvCfg

@configclass
class GRH1PulsStandupFlatEnvCfg(StandupEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 平地
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.terminations.terrain_out_of_bounds = None
        self.curriculum.terrain_levels = None

        # critic 不需要 height_scan（平地无高度场）
        self.observations.critic.height_scan = None

        if self.__class__.__name__ == "GRH1PulsStandupFlatEnvCfg":
            self.disable_zero_weight_rewards()
```

### 3.8 PPO 训练参数 — `isaac_lab/tasks/standup/config/grh1_puls/rsl_rl_ppo_cfg.py`

**新建文件。** 参照 HoST 的 `G1CfgPPO` 配置：

```python
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.rsl_rl_cfg import RslRlPpoAlgorithmCfg, RslRlPpoRunnerCfg
from isaaclab_tasks.manager_based.manager_based_rl_env_cfg import ManagerBasedRLEnvCfg

@configclass
class GRH1PulsStandupPPOCfg:
    runner = RslRlPpoRunnerCfg(
        experiment_name="grh1_puls_standup",
        run_name="",
        max_iterations=12000,        # 与 HoST 一致
        save_interval=500,
        init_at_random_ep_len=True,
    )
    policy = RslRlPpoAlgorithmCfg(
        init_noise_std=0.8,           # 与 HoST G1 一致
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256],
        entropy_coef=0.01,
        value_smoothness_coef=0.1,
    )
```

### 3.9 训练入口 — `isaac_lab/scripts/train_standup.py`

**新建文件。** Isaac Lab 标准训练脚本模式：

```python
import argparse
from isaaclab.app import AppLauncher

# 解析命令行参数
parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="grh1_puls_standup_flat")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# 启动 Isaac Sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.io import dump_yaml
from isaac_lab.tasks.standup.config.grh1_puls.flat_env_cfg import GRH1PulsStandupFlatEnvCfg
from isaac_lab.tasks.standup.config.grh1_puls.rsl_rl_ppo_cfg import GRH1PulsStandupPPOCfg

from rsl_rl.runners import OnPolicyRunner

def main():
    env_cfg = GRH1PulsStandupFlatEnvCfg()
    env_cfg.seed = 1
    env = ManagerBasedRLEnv(cfg=env_cfg)

    ppo_cfg = GRH1PulsStandupPPOCfg()
    runner = OnPolicyRunner(env, env_cfg.to_dict(), ppo_cfg.to_dict(),
                            log_dir="./logs/grh1_puls_standup")

    runner.learn(num_learning_iterations=ppo_cfg.runner.max_iterations,
                 init_at_random_ep_len=True)

    simulation_app.close()

if __name__ == "__main__":
    main()
```

> **注意**：`rsl_rl_ppo_cfg.py` 和 `train_standup.py` 中的 RSL-RL API（`RslRlPpoRunnerCfg`、`OnPolicyRunner` 等）依赖于目标容器中安装的 `rsl_rl` 版本。执行时需要参照容器内实际 API 微调参数名。

---

## 第四部分：运行环境与 PYTHONPATH

### 使用的 Docker 镜像

当前 G1 训练的 `htwk-gym:latest` 只含 Isaac Gym。Isaac Lab 训练需要使用：

```bash
docker run -it --gpus all --name host-isaac-lab \
  -e ACCEPT_EULA=Y \
  -v /data/WorkSpace/RobotTrain/robot_lab/HoST:/workspace/HoST \
  isaac-lab-base:5.1 bash
```

### PYTHONPATH 设置

在训练容器中必须设置（建议写入 `~/.bashrc`）：

```bash
export PYTHONPATH=/workspace/HoST:$PYTHONPATH
```

这样 `from isaac_lab.common.mdp import *` 等 HoST 内部 import 才能正常解析。

### 训练启动命令

```bash
cd /workspace/HoST/isaac_lab
python scripts/train_standup.py --task grh1_puls_standup_flat
```

---

## 第五部分：实施步骤

### 阶段 A：素材和公共代码 (Day 1-2)

| 步骤 | 任务 | 产出 |
|------|------|------|
| A1 | 复制 URDF + meshes 到 `HoST/resources/robots/grh1-puls/` | 素材就位 |
| A2 | 复制 `mdp/*.py` 到 `HoST/isaac_lab/common/mdp/` | 通用函数就位 |
| A3 | 复制 `velocity_env_cfg.py` → `common/base_env_cfg.py` | 父类就位 |
| A4 | 创建所有必需的 `__init__.py` 空文件（共 8 个，见下方清单） | 包结构就绪 |
| A5 | 修改 `common/base_env_cfg.py`：将 `import robot_lab.tasks...mdp` 改为 `import isaac_lab.common.mdp` | import 闭环 |
| A6 | 在训练容器中验证 `PYTHONPATH=/workspace/HoST python -c 'import isaac_lab.common.mdp'` 成功 | 基础设施就绪 |

**A4 需要创建的 `__init__.py` 清单：**

| 文件 | 用途 |
|------|------|
| `HoST/isaac_lab/__init__.py` | 让 `import isaac_lab` 生效 |
| `HoST/isaac_lab/common/__init__.py` | 让 `import isaac_lab.common` 生效 |
| `HoST/isaac_lab/assets/__init__.py` | 让 `import isaac_lab.assets` 生效 |
| `HoST/isaac_lab/tasks/__init__.py` | **关键！** 让 `import isaac_lab.tasks` 生效 |
| `HoST/isaac_lab/tasks/standup/__init__.py` | 让 `import isaac_lab.tasks.standup` 生效 |
| `HoST/isaac_lab/tasks/standup/mdp/__init__.py` | 让 `import isaac_lab.tasks.standup.mdp` 生效 |
| `HoST/isaac_lab/tasks/standup/config/__init__.py` | 让 config 成为包 |
| `HoST/isaac_lab/tasks/standup/config/grh1_puls/__init__.py` | 让 `import isaac_lab.tasks.standup.config.grh1_puls` 生效 |

> **提示**：`common/mdp/__init__.py` 已从外部复制（含 import 语句），无需新建，也不需要修改——`isaaclab` 和 `isaaclab_tasks` 的 import 都是 pip 包引用，保持不变。

### 阶段 B：起身任务代码 (Day 3-5)

| 步骤 | 任务 | 依赖 |
|------|------|------|
| B2 | 新建 `isaac_lab/tasks/standup/mdp/rewards.py`（task/regu/style/target 四组全部 30+ 项） | - |
| B3 | 新建 `isaac_lab/tasks/standup/mdp/events.py`（pulling force + domain rand） | - |
| B4 | 新建 `isaac_lab/tasks/standup/mdp/terminations.py` | - |
| B5 | 新建 `isaac_lab/tasks/standup/mdp/observations.py` | - |
| B6 | 新建 `isaac_lab/tasks/standup/standup_env_cfg.py` | B1-B5 |
| B7 | 新建 `isaac_lab/tasks/standup/config/grh1_puls/flat_env_cfg.py` | B6 |
| B8 | 新建 `isaac_lab/tasks/standup/config/grh1_puls/rsl_rl_ppo_cfg.py` | - |
| B9 | 新建 `isaac_lab/scripts/train_standup.py` | B7,B8 |

### 阶段 C：训练和调参 (Day 6-14)

| 步骤 | 任务 | 预期 |
|------|------|------|
| C1 | 首轮训练（平地，pulling force=60N） | 验证 pipeline |
| C2 | 调整 reward weights（参考 HoST README Tips） | 改善训练曲线 |
| C3 | 调 stiffness/damping（膝/髋可能 1.3-1.5x） | 改善动作质量 |
| C4 | 加多地形变体（platform/slope/wall） | 扩展能力 |

---

## 第六部分：关键参数速查

| 参数 | G1 | GRH1-PULS | 来源公式 |
|------|----|-----------|---------|
| 站高 (base) | 0.75m | 0.44m | 实测 |
| target_head_height | 1.0m | 0.52m | ~75% 总高 |
| phase1/2 height | 0.45m | 0.18m | 35% 站高 |
| phase3 height | 0.65m | 0.31m | 70% 站高 |
| threshold_height | 0.9m | 0.38m | 70% 站高 |
| pulling force | 100N | 60N | ~60% 重力 |
| action_scale | 1.0→0.25 | 0.3 固定 | Isaac Lab 风格 |
| episode length | 10s | 10s | 不变 |
| policy freq | 50Hz | 100Hz | Isaac Lab 默认 |

---
## 注意事项

1. **不碰当前 G1 训练** — 所有新代码在 `HoST/isaac_lab/` 和 `HoST/resources/robots/grh1-puls/` 中
2. **Height 参数按比例缩放** — GRH1-PULS 约为 G1 的 1/3
3. **joint 名称映射是易错点** — leg_pitch/roll/yaw vs hip_yaw/roll/pitch
4. **stiffness 从 25 起步** — 后续根据训练效果调高（硬件部署需要 1.3-1.5x 仿真值
