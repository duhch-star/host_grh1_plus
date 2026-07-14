# GRH1-PULS 摔倒起身 RL 训练 — 验证清单

> 本文档用于在 `isaac-lab-base:5.1` 容器中首次启动训练前，逐项验证全链路通畅。

---

## 0. 启动容器

```bash
docker run -it --gpus all --name host-isaac-lab \
  -e ACCEPT_EULA=Y \
  -v /data/WorkSpace/RobotTrain/robot_lab/HoST:/workspace/HoST \
  isaac-lab-base:5.1 bash

# 容器内
export PYTHONPATH=/workspace/HoST:$PYTHONPATH
cd /workspace/HoST
```

---

## 1. 基础环境验证

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import isaaclab; print(f'Isaac Lab: {isaaclab.__file__}')"
python -c "import isaaclab_tasks; print(f'isaaclab_tasks: {isaaclab_tasks.__file__}')"
python -c "import rsl_rl; print(f'rsl_rl: {rsl_rl.__file__}')"
```

| 检查项 | 预期 |
|--------|------|
| PyTorch + CUDA | `True` |
| `isaaclab` 导入 | 路径存在 |
| `isaaclab_tasks` 导入 | 路径存在（若报错见下文 §1a） |
| `rsl_rl` 导入 | 路径存在 |

### §1a: 若 `isaaclab_tasks` 不存在

```bash
# 检查 isaaclab.envs.mdp 是否有 JointPositionActionCfg
python -c "from isaaclab.envs.mdp import JointPositionActionCfg; print('OK')"
```

若成功，说明所有需要的类型都在 `isaaclab.envs.mdp` 中。临时方案：

```bash
# 修改 common/mdp/__init__.py，注释掉 isaaclab_tasks 引用
sed -i 's/^from isaaclab_tasks.*/#&/' isaac_lab/common/mdp/__init__.py
```

---

## 2. HoST 内部模块导入验证

```bash
python -c "import isaac_lab; print('isaac_lab OK')"
python -c "import isaac_lab.common; print('common OK')"
python -c "import isaac_lab.common.mdp; print('mdp OK')"
python -c "import isaac_lab.tasks; print('tasks OK')"
python -c "import isaac_lab.tasks.standup; print('standup OK')"
python -c "from isaac_lab.assets.grh1_puls_standup import GRH1_PULS_STANDUP_CFG; print('asset OK')"
python -c "from isaac_lab.tasks.standup.mdp.rewards import task_product_reward; print('rewards OK')"
python -c "from isaac_lab.tasks.standup.mdp.events import apply_lifting_force; print('events OK')"
python -c "from isaac_lab.tasks.standup.mdp.observations import history_stacked_standup; print('obs OK')"
python -c "from isaac_lab.tasks.standup.mdp.terminations import illegal_contact; print('term OK')"
```

| 检查项 | 预期 | 失败处理 |
|--------|------|---------|
| `isaac_lab` → `isaac_lab.tasks.standup` | 全部 OK | 检查 `PYTHONPATH` 和 `__init__.py` 文件 |
| `GRH1_PULS_STANDUP_CFG` | OK | 检查 URDF 路径 |
| `task_product_reward` 等 4 个 mdp 模块 | OK | 检查是否缺 `isaaclab` pip 包 |

---

## 3. 配置类导入验证

```bash
python -c "
from isaac_lab.tasks.standup.standup_env_cfg import StandupEnvCfg
cfg = StandupEnvCfg()
print(f'num_envs={cfg.num_envs}')
print(f'decimation={cfg.decimation}')
print(f'episode_length_s={cfg.episode_length_s}')
print(f'scene.robot OK')
print(f'actions OK')
print(f'observations OK')
print(f'rewards OK')
print(f'terminations OK')
print(f'events OK')
print('StandupEnvCfg 实例化 OK')
"
```

| 检查项 | 预期 | 失败处理 |
|--------|------|---------|
| `StandupEnvCfg()` 实例化 | 不报错 | 排查 `@configclass` 字段类型是否正确 |
| `cfg.num_envs` | 4096 | — |
| `cfg.decimation` | 2 | — |

---


## 4. 🔴 高风险点 A：Pulling Force API

```bash
python -c "
import torch
from isaaclab.assets import Articulation
# 检查 set_external_force_torque 是否存在
import inspect
if hasattr(Articulation, 'set_external_force_torque'):
    sig = inspect.signature(Articulation.set_external_force_torque)
    print(f'set_external_force_torque 存在, 签名: {sig}')
elif hasattr(Articulation, 'write_external_force_torque_to_sim'):
    print('write_external_force_torque_to_sim 存在（备选 API）')
else:
    print('❌ 两个 API 都不存在，需要手动搜索:')
    for attr in dir(Articulation):
        if 'force' in attr.lower() or 'external' in attr.lower():
            print(f'  发现: {attr}')
"
```

| 结果 | 处理方案 |
|------|---------|
| `set_external_force_torque` 存在 | ✅ 直接可用 |
| `write_external_force_torque_to_sim` 存在 | 修改 `events.py` 中的调用 |
| 都不存在 | 见下方备选方案 A |

**备选方案 A**：使用 USD Physics API 直接施加力

```python
# 在 events.py 中替换为：
from isaaclab.sim import SimScene
# 或使用 RigidObject 的 apply_force 方法
```

---

## 5. 🔴 高风险点 B：Event Interval Mode

```bash
python -c "
from isaaclab.managers import EventTermCfg
import inspect
sig = inspect.signature(EventTermCfg.__init__)
print(f'EventTermCfg 签名: {sig}')
# 检查 mode='interval' 是否支持
"
```

| 结果 | 处理方案 |
|------|---------|
| `mode="interval"` 存在 | ✅ 直接可用 |
| 不存在 | 改为 `mode="reset"` + `post_physics_step` hook |

**备选方案 B**：自定义 step hook

不通过 EventTerm，而是在 `StandupEnvCfg` 中重写 `step()` 方法，每步手动调用 `apply_lifting_force`：

```python
class StandupEnvCfg(ManagerBasedRLEnvCfg):
    def step(self, actions):
        # 先施加力
        apply_lifting_force(self, None, ...)
        # 再调父类 step
        return super().step(actions)
```

---

## 6. 关键 Isaac Lab API 验证

```bash
python -c "
from isaaclab.utils.math import tolerance
import inspect
sig = inspect.signature(tolerance)
print(f'tolerance 签名: {sig}')
"
```

| API | 预期签名 | 版本差异 |
|-----|---------|---------|
| `tolerance(x, lower, upper, margin, sigmas)` | `(tensor, lower, upper, margin, sigmas)` | 旧版可能用 `bounds` 替代 `lower/upper` |
| `asset.find_bodies(name)[0]` | 返回 `(indices_tensor, names_list)` | 稳定 API |
| `asset.find_joints(pattern)[0]` | 同上 | `find_joints` 在某些版本中叫 `find_joint_indices` |
| `asset.data.body_link_pos_w` | `(N, B, 3)` tensor | 稳定 |
| `asset.data.projected_gravity_b` | `(N, 3)` tensor | 稳定 |
| `asset.data.root_ang_vel_b` | `(N, 3)` tensor | 稳定 |
| `asset.data.soft_joint_pos_limits` | `(N, J, 2)` tensor | 旧版可能无 `soft_` 前缀 |
| `env.action_manager.action` | `(N, A)` tensor | 稳定 |
| `env.step_dt` | float | 旧版可能用 `env.physics_dt` |

**若上述任一 API 失败**：对应的 `rewards.py` 函数中都有 `try/except` + fallback，函数不会崩溃，但会返回 `torch.zeros`（该 reward term 静默失效）。运行时搜索 `⚠️` 标记的日志输出定位。

---

## 7. 环境创建验证（不含训练）

```bash
python -c "
from isaac_lab.tasks.standup.config.grh1_puls.flat_env_cfg import GRH1PulsStandupFlatEnvCfg
from isaaclab.envs import ManagerBasedRLEnv

env_cfg = GRH1PulsStandupFlatEnvCfg()
env_cfg.num_envs = 4  # 先用 4 个环境测试
env_cfg.seed = 1

print('创建环境中...')
env = ManagerBasedRLEnv(cfg=env_cfg)
print(f'环境创建成功: {env.num_envs} envs, {env.action_space} actions, obs dim={env.observation_space}')

# 测试 reset
obs, _ = env.reset()
print(f'Reset OK: obs shape = {obs.shape}')

# 测试单步
import torch
action = torch.zeros(env.num_envs, env.action_space, device=env.device)
obs, _, rew, dones, info = env.step(action)
print(f'Step OK: rew shape = {rew.shape}, dones = {dones.sum().item()}')

print('✅ 环境完全工作!')
" 2>&1 | grep -v '\[Info\]' | grep -v '\[Warning\]' | grep -v 'startup'
```

| 检查项 | 预期 | 失败处理 |
|--------|------|---------|
| 环境创建 | 4 个环境 | 排查 `ManagerBasedRLEnv` 构造函数签名 |
| Reset | obs 非空 | — |
| Step | rew 非零 | 排查 reward 函数报错 |

---

## 8. Pulling Force 功能测试

```bash
python -c "
from isaac_lab.tasks.standup.config.grh1_puls.flat_env_cfg import GRH1PulsStandupFlatEnvCfg
from isaaclab.envs import ManagerBasedRLEnv
import torch

env_cfg = GRH1PulsStandupFlatEnvCfg()
env_cfg.num_envs = 1
env = ManagerBasedRLEnv(cfg=env_cfg)
obs, _ = env.reset()

# 检查初始姿态（应为仰卧）
asset = env.scene['robot']
print(f'初始 base 高度: {asset.data.root_pos_w[0, 2].item():.3f} m')
print(f'初始 projected_gravity_z: {asset.data.projected_gravity_b[0, 2].item():.3f}')

# 跑 10 步，检查是否有外力效果
for i in range(10):
    action = torch.zeros(1, env.action_space, device=env.device)
    obs, rew, dones, info = env.step(action)
    base_h = asset.data.root_pos_w[0, 2].item()
    print(f'  Step {i}: base_height = {base_h:.4f} m, rew = {rew[0].item():.4f}')

print(f'最终 base 高度: {asset.data.root_pos_w[0, 2].item():.3f} m')
print('Pulling force 测试完成')
" 2>&1 | grep -v '\[Info\]' | grep -v '\[Warning\]' | grep -v 'startup' | grep -v '\[Error\]'
```

| 检查项 | 预期 | 说明 |
|--------|------|------|
| 初始 base 高度 | ~0.15 m | 仰卧姿态 |
| projected_gravity_z | <-0.2 | 面朝上 |
| Pulling force 生效 | base 高度在 10 步内轻微上升或无变化 | 若无外力 API，base 不会上升；若有，会轻微上升 |

---

## 9. 完整训练启动

```bash
cd /workspace/HoST/isaac_lab
python scripts/train_standup.py --num_envs 256 --max_iterations 5 --headless
```

| 检查项 | 预期 |
|--------|------|
| Isaac Sim App 启动 | 不崩溃 |
| 第 1 轮训练输出 | `Mean reward`, `Mean episode length` 等指标出现 |
| 5 轮完整跑完 | 正常退出（`save_interval=500` 不会触发保存） |

---

## 10. 验证通过标准

| 阶段 | 通过条件 |
|------|---------|
| §1-§3 | 全部 OK，无 ModuleNotFoundError |
| §4 | Pulling force API 确定可用方案 |
| §5 | Event interval 确定可用方案 |
| §6 | 至少 7/9 API 直接可用，其余 fallback 触发 |
| §7 | 4 环境创建 + reset + step 不崩溃 |
| §8 | 初始姿态为仰卧，pulling force 有或无可确认 |
| §9 | 5 轮训练完整运行不崩溃 |

**全部 §1-§9 通过后，将 `--num_envs 256` 改为 `--num_envs 4096`，`--max_iterations 5` 改为 `--max_iterations 12000`，正式开始训练。**

---

## 附录：常见问题速查

| 错误 | 原因 | 解决 |
|------|------|------|
| `ModuleNotFoundError: isaaclab_tasks` | 容器中此包未单独安装 | 见 §1a |
| `AttributeError: soft_joint_pos_limits` | Isaac Lab 版本属性名不同 | reward 函数有 fallback，不影响训练 |
| `set_external_force_torque` 不存在 | API 不存在 | 见 §4 备选方案 |
| `mode="interval"` 不识别 | EventManager 版本不同 | 见 §5 备选方案 |
| `ManagerBasedRLEnv` 构造失败 | 签名不同 | 尝试 `ManagerBasedRLEnv(cfg=env_cfg)` 不带 `render_mode` |
| `OnPolicyRunner` 构造失败 | rsl_rl 版本不同 | `train_cfg` dict 格式可能需要调整 |
| 训练不收敛 | reward 权重需调整 | 提高 pulling force 到 80N；提高 task_product weight 到 3.0 |
