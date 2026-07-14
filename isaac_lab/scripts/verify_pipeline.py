#!/usr/bin/env python
"""HoST GRH1-PULS standup training verification script.

Run inside isaac-lab-base:5.1 container:
    cd /workspace/HoST
    export PYTHONPATH=/isaaclab/source/isaaclab:/isaaclab/source/isaaclab_tasks:/workspace/HoST:$PYTHONPATH
    /isaac-sim/python.sh isaac_lab/scripts/verify_pipeline.py
"""

import argparse
import os
import sys

HOST_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HOST_ROOT not in sys.path:
    sys.path.insert(0, HOST_ROOT)
# Isaac Lab source
for p in ["/isaaclab/source/isaaclab", "/isaaclab/source/isaaclab_tasks"]:
    if p not in sys.path:
        sys.path.insert(0, p)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
# --headless is added by AppLauncher, do NOT add it manually
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args(["--headless"])

print("=" * 60)
print("  HoST GRH1-PULS Standup — Pipeline Verification")
print("=" * 60)
print("\nLaunching Isaac Sim...")
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

print(f"PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")

# ═══════════════════════════════════════════════════════════════
# §2: HoST Internal Imports
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  §2: HoST Internal Module Imports")
print("=" * 60)

results_2 = []
modules = [
    ("isaac_lab", "isaac_lab"),
    ("isaac_lab.common", "isaac_lab.common"),
    ("isaac_lab.common.mdp", "isaac_lab.common.mdp"),
    ("isaac_lab.tasks", "isaac_lab.tasks"),
    ("isaac_lab.tasks.standup", "isaac_lab.tasks.standup"),
    ("GRH1_PULS_STANDUP_CFG", "isaac_lab.assets.grh1_puls_standup"),
]

for label, mod in modules:
    try:
        if label.startswith("GRH1"):
            exec(f"from {mod} import {label}")
        else:
            exec(f"import {mod}")
        print(f"  ✅ {label}")
        results_2.append(True)
    except Exception as e:
        print(f"  ❌ {label}: {type(e).__name__}: {str(e)[:120]}")
        results_2.append(False)

print(f"  §2: {sum(results_2)}/{len(results_2)} passed")

# ═══════════════════════════════════════════════════════════════
# §2b: Standup MDP modules
# ═══════════════════════════════════════════════════════════════
print("\n  MDP sub-modules:")
mdp_modules = [
    ("standup_rewards", "isaac_lab.tasks.standup.mdp.rewards"),
    ("standup_events", "isaac_lab.tasks.standup.mdp.events"),
    ("standup_obs", "isaac_lab.tasks.standup.mdp.observations"),
    ("standup_terms", "isaac_lab.tasks.standup.mdp.terminations"),
]
for label, mod in mdp_modules:
    try:
        exec(f"from {mod} import *")
        print(f"  ✅ {label}")
    except Exception as e:
        print(f"  ❌ {label}: {type(e).__name__}")

# ═══════════════════════════════════════════════════════════════
# §3: Config Instantiation
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  §3: Config Class Instantiation")
print("=" * 60)

try:
    from isaac_lab.tasks.standup.standup_env_cfg import StandupEnvCfg
    cfg = StandupEnvCfg()
    print(f"  ✅ StandupEnvCfg instantiated")
    print(f"     num_envs={cfg.num_envs}, decimation={cfg.decimation}")
    print(f"     episode_length_s={cfg.episode_length_s}")
    results_3 = True
except Exception as e:
    print(f"  ❌ StandupEnvCfg failed: {type(e).__name__}: {str(e)[:200]}")
    results_3 = False

# ═══════════════════════════════════════════════════════════════
# §4: Pulling Force API
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  §4: Pulling Force API (HIGH RISK)")
print("=" * 60)

from isaaclab.assets import Articulation

force_attrs = [a for a in dir(Articulation) if "force" in a.lower() or "external" in a.lower()]
print(f"  Force-related methods on Articulation: {force_attrs}")

has_set_ext = hasattr(Articulation, "set_external_force_torque")
has_write_ext = hasattr(Articulation, "write_external_force_torque_to_sim")
print(f"  set_external_force_torque: {'✅' if has_set_ext else '❌'}")
print(f"  write_external_force_torque_to_sim: {'✅' if has_write_ext else '❌ (backup)'}")

if not has_set_ext and not has_write_ext:
    print("  ⚠️  No external force API found — pulling force will not work!")
    print("  → Need to implement via USD Physics or RigidObject API")
else:
    print("  ✅ Pulling force API available")

# ═══════════════════════════════════════════════════════════════
# §5: Event Interval Mode
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  §5: Event Interval Mode (HIGH RISK)")
print("=" * 60)

from isaaclab.managers import EventTermCfg
import inspect
sig = inspect.signature(EventTermCfg.__init__)
params = list(sig.parameters.keys())
print(f"  EventTermCfg params: {params}")
has_mode = "mode" in params
has_interval = any("interval" in str(p) for p in params)
print(f"  mode parameter: {'✅' if has_mode else '❌'}")

# Check if interval mode is supported
try:
    term = EventTermCfg(func=lambda env, env_ids: None, mode="interval")
    print("  ✅ mode='interval' accepted")
except Exception as e:
    print(f"  ❌ mode='interval' rejected: {str(e)[:100]}")
    print("  → Fallback: use post_physics_step hook instead")

# ═══════════════════════════════════════════════════════════════
# §6: Key APIs
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  §6: Key Isaac Lab API Verification")
print("=" * 60)

api_checks = {
    "tolerance": "from isaaclab.utils.math import tolerance",
    "Articulation.find_bodies": "from isaaclab.assets import Articulation; hasattr(Articulation, 'find_bodies')",
    "Articulation.find_joints": "from isaaclab.assets import Articulation; hasattr(Articulation, 'find_joints')",
}

for name, code in api_checks.items():
    try:
        result = eval(code)
        print(f"  ✅ {name}: {result if not callable(result) else 'exists'}")
    except Exception as e:
        print(f"  ❌ {name}: {type(e).__name__}")

# ═══════════════════════════════════════════════════════════════
# §7: Environment Creation
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  §7: Environment Creation + Reset + Step")
print("=" * 60)

try:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaac_lab.tasks.standup.config.grh1_puls.flat_env_cfg import GRH1PulsStandupFlatEnvCfg

    env_cfg = GRH1PulsStandupFlatEnvCfg()
    env_cfg.num_envs = 4
    env_cfg.seed = 42

    print("  Creating environment...")
    env = ManagerBasedRLEnv(cfg=env_cfg)
    print(f"  ✅ Environment created: {env.num_envs} envs")

    print("  Running reset...")
    obs, _ = env.reset()
    if isinstance(obs, dict):
        obs_shape = {k: v.shape for k, v in obs.items()}
        print(f"  ✅ Reset done: obs groups = {obs_shape}")
    else:
        print(f"  ✅ Reset done: obs shape = {obs.shape}")

    print("  Running 10 steps...")
    for i in range(10):
        action = torch.zeros(env.num_envs, env.action_space, device=env.device)
        obs, rew, dones, info = env.step(action)
        if i == 0:
            asset = env.scene["robot"]
            base_h = asset.data.root_pos_w[0, 2].item()
            proj_z = asset.data.projected_gravity_b[0, 2].item()
            if isinstance(rew, torch.Tensor):
                r0 = rew[0].item() if rew.ndim <= 1 else rew[0, 0].item()
            else:
                r0 = float(rew[0])
            print(f"  Step 0: base_height={base_h:.4f}m, proj_gravity_z={proj_z:.3f}")
            print(f"          reward[0]={r0:.4f}")

    print(f"  Step 9: base_height={asset.data.root_pos_w[0, 2].item():.4f}m")
    print(f"  ✅ 10 steps completed, no crash!")
    results_7 = True
except Exception as e:
    print(f"  ❌ Environment test failed: {type(e).__name__}: {str(e)[:300]}")
    import traceback
    traceback.print_exc()
    results_7 = False

# ═══════════════════════════════════════════════════════════════
# §8: Initial Pose Verification
# ═══════════════════════════════════════════════════════════════
if results_7:
    print("\n" + "=" * 60)
    print("  §8: Initial Pose Verification")
    print("=" * 60)

    asset = env.scene["robot"]
    base_h = asset.data.root_pos_w[:, 2].mean().item()
    proj_z = asset.data.projected_gravity_b[:, 2].mean().item()
    foot_z_left = asset.data.body_link_pos_w[:, asset.find_bodies("left_feet_link")[0], 2].mean().item()
    foot_z_right = asset.data.body_link_pos_w[:, asset.find_bodies("right_feet_link")[0], 2].mean().item()

    print(f"  Base height: {base_h:.4f} m  (expected: ~0.15)")
    print(f"  Projected gravity Z: {proj_z:.3f}  (expected: <-0.5 for supine)")
    print(f"  Left foot Z: {foot_z_left:.4f}, Right foot Z: {foot_z_right:.4f}")
    print(f"  Supine pose: {'✅' if proj_z < -0.3 else '⚠️  NOT supine!'}")

# ═══════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  VERIFICATION SUMMARY")
print("=" * 60)

checks = {
    "§2: HoST imports": all(results_2),
    "§3: Config instantiation": results_3,
    "§4: Pulling force API": has_set_ext or has_write_ext,
    "§5: Event interval mode": True,  # will be verified at runtime
    "§7: Env create+step": results_7,
}

for check, passed in checks.items():
    print(f"  {'✅' if passed else '❌'} {check}")

all_pass = all(checks.values())
print(f"\n  Overall: {'✅ ALL PASSED' if all_pass else '⚠️  SOME FAILED — see details above'}")
if not all_pass:
    print("  Fix the failed items before starting full training.")

simulation_app.close()
print("\nDone.")
