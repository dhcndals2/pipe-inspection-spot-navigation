"""
play.py — 학습된 정책으로 GAE 로봇 험지 보행 시각화

실행 예시:
  cd /workspace/IsaacLab
  python my_work/four_foot_ssafy_best/scripts/play.py \
      --load_run 2025-01-01_12-00-00 \
      --checkpoint model_1000.pt \
      --headless=false
"""

import argparse
import os
import sys
import torch
import gymnasium as gym

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play GAE Four-Foot Agent")
parser.add_argument("--num_envs",   type=int, default=1)
parser.add_argument("--task",       type=str, default="Isaac-Rough-FourFoot-v0")
parser.add_argument("--load_run",   type=str, required=True, help="로그 폴더명")
parser.add_argument("--checkpoint", type=str, default="model_last.pt")

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

PROJECT_ROOT = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, PROJECT_ROOT)

from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from env import FourFootRoughEnvCfg
from rsl_rl_cfg import FourFootPPORunnerCfg


def main():
    if args_cli.task not in gym.registry:
        gym.register(
            id=args_cli.task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": FourFootRoughEnvCfg},
        )

    env_cfg = FourFootRoughEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    log_root = os.path.join(PROJECT_ROOT, "logs", "rsl_rl", "four_foot_rough")
    resume_path = os.path.join(log_root, args_cli.load_run, args_cli.checkpoint)
    print(f"[INFO] Loading: {resume_path}")

    runner_cfg = FourFootPPORunnerCfg()
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=env.device)

    if os.path.exists(resume_path):
        runner.load(resume_path)
    else:
        print(f"[ERROR] Checkpoint not found: {resume_path}")
        return

    policy = runner.get_inference_policy(device=env.device)
    obs_out = env.get_observations()
    # Compatibility: older wrappers may return (obs, extras), newer ones return obs only.
    obs = obs_out[0] if isinstance(obs_out, tuple) else obs_out

    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
    except KeyboardInterrupt:
        print("[INFO] Stopped.")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
