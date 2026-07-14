import argparse, inspect
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args, _ = p.parse_known_args(["--headless"])
launcher = AppLauncher(args)
app = launcher.app

def main():
    from isaaclab.sim import PhysxCfg, SimulationCfg
    print("PhysxCfg params:", list(inspect.signature(PhysxCfg.__init__).parameters.keys()), flush=True)
    print("SimulationCfg params:", list(inspect.signature(SimulationCfg.__init__).parameters.keys()), flush=True)
    app.close()

if __name__ == "__main__":
    main()
