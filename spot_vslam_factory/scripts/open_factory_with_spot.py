"""Open factory map and spawn Spot for scale check."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BASELINE_ROOT = "/workspace/isaaclab/my_work/spot_official_baseline"

if BASELINE_ROOT not in sys.path:
    sys.path.insert(0, BASELINE_ROOT)


parser = argparse.ArgumentParser(description="Open factory map and spawn Spot")
parser.add_argument(
    "--usd",
    type=str,
    default="/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda",
    help="Factory USD path",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of Spot instances")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Omniverse/Isaac imports must happen after app launch.
import gymnasium as gym
import torch
from isaaclab.terrains import TerrainImporterCfg

from env_spot_rough_depth import SpotRoughDepthEnvCfg_PLAY


def main() -> None:
    task_id = "Isaac-Spot-Factory-Size-Check-v0"
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
        )

    env_cfg = SpotRoughDepthEnvCfg_PLAY()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.env_spacing = 8.0
    env_cfg.curriculum = None
    env_cfg.sim.device = "cpu"
    env_cfg.sim.use_fabric = False

    # Keep Spot almost stationary for easy size inspection.
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.commands.base_velocity.rel_standing_envs = 1.0
    env_cfg.commands.base_velocity.debug_vis = False

    env_cfg.events.push_robot = None
    env_cfg.terminations.terrain_out_of_bounds = None
    # Size-check mode: disable terrain/depth sensors to avoid mesh path constraints on custom USD.
    env_cfg.scene.height_scanner = None
    env_cfg.scene.front_depth_camera = None
    env_cfg.observations.policy.height_scan = None
    env_cfg.observations.policy.depth_features = None
    env_cfg.scene.terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="usd",
        usd_path=os.path.abspath(args_cli.usd),
        collision_group=-1,
        debug_vis=False,
    )

    print(f"[INFO] Loading map: {os.path.abspath(args_cli.usd)}")
    env = gym.make(task_id, cfg=env_cfg)

    obs_out = env.reset()
    obs = obs_out[0] if isinstance(obs_out, tuple) else obs_out
    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    actions = torch.zeros(
        (base_env.num_envs, base_env.action_manager.total_action_dim),
        device=base_env.device,
        dtype=torch.float32,
    )

    print("[INFO] Spot spawned. Running viewer loop...")
    try:
        while simulation_app.is_running():
            obs, _, _, _, _ = env.step(actions)
    except KeyboardInterrupt:
        print("[INFO] Stopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
