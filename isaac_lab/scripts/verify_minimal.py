"""Minimal env test with full traceback."""
import argparse, traceback
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args, _ = p.parse_known_args(["--headless"])
launcher = AppLauncher(args)
app = launcher.app

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import configclass
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
import isaaclab.sim as sim_utils
from isaac_lab.assets.grh1_puls_standup import GRH1_PULS_STANDUP_CFG

@configclass
class MinSceneCfg(InteractiveSceneCfg):
    num_envs = 4
    env_spacing = 3.0
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane",
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7),
    )
    robot = GRH1_PULS_STANDUP_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

@configclass
class MinEnvCfg(ManagerBasedRLEnvCfg):
    num_envs = 4
    decimation = 2
    episode_length_s = 10
    seed = 1
    sim = sim_utils.SimulationCfg(
        dt=0.005, render_interval=2, gravity=(0,0,-9.81),
        physx=sim_utils.PhysxCfg(solver_type=1, min_position_iteration_count=4, max_position_iteration_count=8),
    )
    scene = MinSceneCfg()
    # Required fields — use empty config classes to satisfy validation
    from isaaclab.managers import ActionManagerCfg, ObservationManagerCfg, RewardManagerCfg, TerminationManagerCfg
    actions = ActionManagerCfg()
    observations = ObservationManagerCfg()
    rewards = RewardManagerCfg()
    terminations = TerminationManagerCfg()

print("[TEST] Creating env...", flush=True)
try:
    env = ManagerBasedRLEnv(cfg=MinEnvCfg())
    print("[TEST] ✅ Env created!", flush=True)
    obs, _ = env.reset()
    asset = env.scene["robot"]
    print(f"[TEST] Base h={asset.data.root_pos_w[0,2]:.3f}m, grav_z={asset.data.projected_gravity_b[0,2]:.3f}", flush=True)
    for i in range(3):
        obs, rew, dones, _ = env.step(torch.zeros(4, env.action_space, device=env.device))
    print(f"[TEST] 3 steps OK, rew={rew[0,0]:.4f}", flush=True)
    env.close()
except Exception:
    traceback.print_exc()
app.close()
print("[TEST] DONE", flush=True)
