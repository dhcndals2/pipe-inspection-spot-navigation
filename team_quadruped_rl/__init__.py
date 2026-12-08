"""
four_foot_ssafy_best — Rough Terrain Locomotion
Robot: GAE (STS3215 servos, BNO IMU)
"""
import gymnasium as gym
from . import env

gym.register(
    id="Isaac-Rough-FourFoot-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env.FourFootRoughEnvCfg,
    },
)
