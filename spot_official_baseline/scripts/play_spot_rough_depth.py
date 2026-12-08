"""
play_spot_rough_depth.py
- spot_official_baseline의 rough+height+depth 설정 파일로 정책 재생.
"""

import argparse
import os
import sys

import gymnasium as gym
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play Spot (Rough + Height + Depth)")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Isaac-Spot-Rough-Depth-Local-Play-v0")
parser.add_argument("--load_run", type=str, required=True, help="로그 폴더명")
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

try:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
except ImportError:
    from isaaclab_rl.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper

from env_spot_rough_depth import SpotRoughDepthEnvCfg_PLAY
from rsl_rl_cfg_spot_rough_depth import SpotRoughDepthPPORunnerCfg


def _resolve_checkpoint(log_root: str, run_name: str, checkpoint: str) -> str | None:
    run_dir = os.path.join(log_root, run_name)
    if not os.path.isdir(run_dir):
        return None

    ckpt = os.path.join(run_dir, checkpoint)
    if os.path.exists(ckpt):
        return ckpt

    if checkpoint == "model_last.pt":
        candidates = sorted(
            [f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pt")],
            key=lambda x: int(x.split("_")[1].split(".")[0]) if x.split("_")[1].split(".")[0].isdigit() else -1,
        )
        if candidates:
            return os.path.join(run_dir, candidates[-1])

    return None


def main():
    if args_cli.task not in gym.registry:
        gym.register(
            id=args_cli.task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
        )

    env_cfg = SpotRoughDepthEnvCfg_PLAY()
    env_cfg.scene.num_envs = args_cli.num_envs

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    runner_cfg = SpotRoughDepthPPORunnerCfg()
    log_root = os.path.join(PROJECT_ROOT, "logs", "rsl_rl", runner_cfg.experiment_name)
    resume_path = _resolve_checkpoint(log_root, args_cli.load_run, args_cli.checkpoint)

    if resume_path is None:
        print(f"[ERROR] Checkpoint not found under: {os.path.join(log_root, args_cli.load_run)}")
        print(f"        requested checkpoint: {args_cli.checkpoint}")
        return

    print(f"[INFO] Loading: {resume_path}")

    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=env.device)
    runner.load(resume_path)

    policy = runner.get_inference_policy(device=env.device)
    obs_out = env.get_observations()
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
