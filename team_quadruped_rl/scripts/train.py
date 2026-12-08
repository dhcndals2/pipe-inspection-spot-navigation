"""
train.py — GAE 4족 로봇 험지 보행 학습 실행
Docker 경로: /workspace/isaaclab/my_work/four_foot_ssafy_best/scripts/train.py

실행 예시 (Docker 내부):
  cd /workspace/IsaacLab
  python my_work/four_foot_ssafy_best/scripts/train.py --num_envs 4096 --headless
  python my_work/four_foot_ssafy_best/scripts/train.py --num_envs 64   --headless  # 빠른 테스트
"""

import argparse
import sys
import os
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train GAE Four-Foot Rough Terrain")
parser.add_argument("--num_envs",  type=int,  default=4096, help="병렬 환경 수")
parser.add_argument("--task",      type=str,  default="Isaac-Rough-FourFoot-v0")
parser.add_argument("--seed",      type=int,  default=42)

# CLI에서 두 스크립트 경로를 자동으로 찾을 수 있도록 설정
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
from cli_args import add_rsl_rl_args, update_rsl_rl_cfg
add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ─── 경로 설정 ───────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, PROJECT_ROOT)

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

try:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
except ImportError:
    from isaaclab_rl.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper

from env import FourFootRoughEnvCfg
from rsl_rl_cfg import FourFootPPORunnerCfg


def main():
    # 환경 등록
    if args_cli.task not in gym.registry:
        gym.register(
            id=args_cli.task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
        )

    env_cfg = FourFootRoughEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs

    env = gym.make(args_cli.task, cfg=env_cfg,
                   render_mode="rgb_array" if hasattr(args_cli, "video") and args_cli.video else None)
    env = RslRlVecEnvWrapper(env)

    agent_cfg = FourFootPPORunnerCfg()
    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)

    log_root = os.path.join(PROJECT_ROOT, "logs", "rsl_rl")
    new_log_dir = os.path.join(log_root, agent_cfg.experiment_name,
                               datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    runner_cfg = agent_cfg.to_dict() if hasattr(agent_cfg, "to_dict") else agent_cfg.__dict__
    runner = OnPolicyRunner(env, runner_cfg, log_dir=new_log_dir, device=env.device)

    if agent_cfg.resume:
        resume_path = os.path.join(log_root, agent_cfg.experiment_name,
                                   args_cli.load_run, args_cli.checkpoint)
        if os.path.exists(resume_path):
            print(f"[INFO] Loading model: {resume_path}")
            runner.load(resume_path)
        else:
            print(f"[ERROR] Model not found: {resume_path}")
            sys.exit(1)

    print(f"[INFO] Training started — log: {new_log_dir}")
    runner.learn(num_learning_iterations=agent_cfg.max_iterations)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
