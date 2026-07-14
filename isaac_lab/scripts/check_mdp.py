"""Check mdp namespace inside Isaac Sim App context."""
import argparse, sys
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args(["--headless"])
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

def main():
    print("START", flush=True)
    try:
        import isaac_lab.common.mdp as mdp
        items = sorted([x for x in dir(mdp) if not x.startswith("_")])
        print(f"Total mdp symbols: {len(items)}", flush=True)

        checks = {
            "regu": ["joint_acc", "action_rate", "joint_torque", "joint_vel"],
            "obs": ["base_ang", "projected", "joint_pos_reg", "joint_vel_reg", "last_action"],
            "event": ["randomize", "mass", "friction", "actuator", "motor"],
            "term": ["time_out", "illegal", "terminat"],
            "action": ["JointPosition"],
        }
        for cat, patterns in checks.items():
            matches = [x for x in items if any(p in x.lower() for p in patterns)]
            print(f"  {cat}: {matches}", flush=True)

        # Specific checks for functions we need
        needed = [
            "joint_acc_l2", "action_rate_l2", "joint_torques_l2", "joint_vel_l2",
            "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel",
            "last_action", "JointPositionActionCfg", "time_out",
        ]
        found = [n for n in needed if hasattr(mdp, n)]
        missing = [n for n in needed if not hasattr(mdp, n)]
        print(f"  Needed: {len(found)}/{len(needed)} found", flush=True)
        if missing:
            print(f"  MISSING: {missing}", flush=True)

        # Check Articulation API
        from isaaclab.assets import Articulation
        force_attrs = [x for x in dir(Articulation) if "force" in x.lower()]
        print(f"  Force APIs: {force_attrs}", flush=True)
        has_set = hasattr(Articulation, "set_external_force_torque")
        print(f"  set_external_force_torque: {has_set}", flush=True)

        # Check EventTermCfg
        from isaaclab.managers import EventTermCfg
        import inspect
        sig = inspect.signature(EventTermCfg.__init__)
        print(f"  EventTermCfg params: {list(sig.parameters.keys())}", flush=True)

        print("ALL CHECKS PASSED", flush=True)
    except Exception as e:
        print(f"ERROR: {e}", flush=True)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
    simulation_app.close()
    print("DONE", flush=True)
