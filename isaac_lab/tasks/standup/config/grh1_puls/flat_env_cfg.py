# Flat terrain standup config for GRH1-PULS.

from isaaclab.utils import configclass

from isaac_lab.tasks.standup.standup_env_cfg import StandupEnvCfg


@configclass
class GRH1PulsStandupFlatEnvCfg(StandupEnvCfg):
    """GRH1-PULS standup training on flat ground."""

    def __post_init__(self):
        super().__post_init__()

        # Flat terrain — 1×1 grid, locked to level 0 (always flat)
        self.scene.terrain.max_init_terrain_level = 0

        # Disable height scan in critic (flat terrain — no height variation)
        if hasattr(self.observations, "critic") and hasattr(self.observations.critic, "height_scan"):
            self.observations.critic.height_scan = None

        # Disable terrain curriculum (never increase terrain difficulty)
        if hasattr(self.curriculum, "terrain_levels"):
            self.curriculum.terrain_levels = None

        # Disable terrain out-of-bounds termination (flat terrain has no bounds)
        if hasattr(self.terminations, "terrain_out_of_bounds"):
            self.terminations.terrain_out_of_bounds = None
