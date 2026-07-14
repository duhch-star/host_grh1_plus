#!/usr/bin/env python
"""HoST GRH1-PULS standup — Quick verification inside Isaac Sim App context."""

import argparse, os, sys

HOST_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOST_ROOT)
for p in ["/isaaclab/source/isaaclab","/isaaclab/source/isaaclab_tasks"]:
    if p not in sys.path: sys.path.insert(0, p)
# Also add numpy prebundle path
NP = "/isaac-sim/extscache/omni.kit.pip_archive-0.0.0+69cbf6ad.lx64.cp311/pip_prebundle"
if NP not in sys.path: sys.path.insert(0, NP)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args(["--headless"])

print("="*60)
print("  HoST GRH1-PULS — Verification")
print("="*60)
print("Launching Isaac Sim...")
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
print(f"PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")

# Write results to a dedicated file that survives Isaac Sim output noise
LOG = open("/tmp/verify_result.txt", "w")

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()

# --- STEP 1: MDP namespace check ---
log("--- STEP 1: mdp namespace ---")
try:
    import isaac_lab.common.mdp as mdp
    all_items = sorted([x for x in dir(mdp) if not x.startswith("_")])
    needed = ["joint_acc_l2","action_rate_l2","joint_torques_l2","joint_vel_l2",
              "base_ang_vel","projected_gravity","joint_pos_rel","joint_vel_rel",
              "last_action","JointPositionActionCfg","time_out",
              "randomize_rigid_body_mass","randomize_ground_friction",
              "randomize_actuator_gains","randomize_motor_strength"]
    missing = [n for n in needed if not hasattr(mdp, n)]
    found   = [n for n in needed if hasattr(mdp, n)]
    log(f"  {len(found)}/{len(needed)} found")
    if missing:
        log(f"  MISSING: {missing}")
    log(f"  Total mdp symbols: {len(all_items)}")
except Exception as e:
    log(f"  ❌: {type(e).__name__}: {str(e)[:150]}")

# --- STEP 2: Force API ---
log("--- STEP 2: Force API ---")
try:
    from isaaclab.assets import Articulation
    force_attrs = [x for x in dir(Articulation) if "force" in x.lower() or "external" in x.lower()]
    log(f"  Force APIs: {force_attrs}")
except Exception as e:
    log(f"  ❌: {type(e).__name__}")

# --- STEP 3: Event mode ---
log("--- STEP 3: Event mode ---")
try:
    from isaaclab.managers import EventTermCfg
    import inspect
    sig = inspect.signature(EventTermCfg.__init__)
    log(f"  Params: {list(sig.parameters.keys())}")
except Exception as e:
    log(f"  ❌: {type(e).__name__}")

# --- STEP 4: Config ---
log("--- STEP 4: Config Import ---")
try:
    from isaac_lab.tasks.standup.config.grh1_puls.flat_env_cfg import GRH1PulsStandupFlatEnvCfg
    cfg = GRH1PulsStandupFlatEnvCfg()
    log(f"  ✅ OK: {cfg.num_envs} envs, decimation={cfg.decimation}")
    CONFIG_OK = True
except Exception as e:
    log(f"  ❌: {type(e).__name__}: {str(e)[:200]}")
    CONFIG_OK = False

# --- STEP 5: Env test ---
if CONFIG_OK:
    log("--- STEP 5: Environment Test ---")
    try:
        from isaaclab.envs import ManagerBasedRLEnv
        env_cfg = GRH1PulsStandupFlatEnvCfg()
        env = ManagerBasedRLEnv(cfg=env_cfg)
        obs, _ = env.reset()
        asset = env.scene["robot"]
        bh = asset.data.root_pos_w[0,2].item()
        pz = asset.data.projected_gravity_b[0,2].item()
        log(f"  Base height={bh:.4f}m, proj_z={pz:.3f}, supine={'✅' if pz<-0.3 else '⚠️'}")
        nenvs = env.num_envs
        for i in range(5):
            step_out = env.step(torch.zeros(nenvs, 17, device=env.device))
            obs, rew, dones = step_out[0], step_out[2], step_out[3]
        log(f"  5 steps OK (4096 envs), rew[0]={rew[0].item():.4f}")
        log(f"  ✅ Env works!")
    except Exception as e:
        log(f"  ❌: {type(e).__name__}: {str(e)[:200]}")
        import traceback; traceback.print_exc()
else:
    log("--- STEP 5: Skipped (config failed) ---")

LOG.close()

# --- Force API ---
print("\n--- Pulling Force API ---")
from isaaclab.assets import Articulation
force_attrs = [x for x in dir(Articulation) if "force" in x.lower() or "external" in x.lower()]
has_set = hasattr(Articulation, "set_external_force_torque")
has_write = hasattr(Articulation, "write_external_force_torque_to_sim")
print(f"  set_external_force_torque: {'✅' if has_set else '❌'}")
print(f"  write_external_force_torque_to_sim: {'✅' if has_write else '❌'}")
if not has_set and not has_write:
    print(f"  All force methods: {force_attrs}")

# --- Event mode ---
print("\n--- Event Interval Mode ---")
from isaaclab.managers import EventTermCfg
import inspect
sig = inspect.signature(EventTermCfg.__init__)
print(f"  EventTermCfg params: {list(sig.parameters.keys())}")

# --- Quick env test (if config OK) ---
try:
    from isaac_lab.tasks.standup.config.grh1_puls.flat_env_cfg import GRH1PulsStandupFlatEnvCfg
    from isaaclab.envs import ManagerBasedRLEnv

    env_cfg = GRH1PulsStandupFlatEnvCfg()
    env_cfg.num_envs = 4
    env = ManagerBasedRLEnv(cfg=env_cfg)
    obs, _ = env.reset()
    asset = env.scene["robot"]
    base_h = asset.data.root_pos_w[0,2].item()
    proj_z = asset.data.projected_gravity_b[0,2].item()
    print(f"\n--- Env Test ---")
    print(f"  Base height: {base_h:.4f} m")
    print(f"  Proj grav Z: {proj_z:.3f}")
    print(f"  Supine: {'✅' if proj_z < -0.3 else '⚠️'}")

    for i in range(5):
        action = torch.zeros(4, env.action_space, device=env.device)
        obs, rew, dones, info = env.step(action)
    print(f"  5 steps OK, reward[0]={rew[0,0].item():.4f}")
    print(f"  ✅ Environment works!")
except Exception as e:
    print(f"\n--- Env Test ---")
    print(f"  ❌ Failed: {type(e).__name__}: {str(e)[:200]}")
    import traceback
    traceback.print_exc()

print("\nDone.")
simulation_app.close()
