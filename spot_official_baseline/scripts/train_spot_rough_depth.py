"""
train_spot_rough_depth.py
- spot_official_baseline의 rough+height+depth 설정 파일로 학습한다.
"""

import argparse
import os
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train Spot (Rough + Height + Depth)")
parser.add_argument("--num_envs", type=int, default=1024, help="병렬 환경 수")
parser.add_argument("--task", type=str, default="Isaac-Spot-Rough-Depth-Local-v0")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=None, help="학습 iteration 수 override")

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
from cli_args import add_rsl_rl_args, update_rsl_rl_cfg

add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

PROJECT_ROOT = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, PROJECT_ROOT)

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

try:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
except ImportError:
    from isaaclab_rl.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper

from env_spot_rough_depth import SpotRoughDepthEnvCfg
from rsl_rl_cfg_spot_rough_depth import SpotRoughDepthPPORunnerCfg


def _resolve_resume_path(log_root: str, experiment_name: str, load_run: str | None, checkpoint: str | None) -> str | None:
    if not load_run:
        return None
    run_dir = os.path.join(log_root, experiment_name, load_run)
    if not os.path.isdir(run_dir):
        return None

    if checkpoint:
        ckpt_path = os.path.join(run_dir, checkpoint)
        return ckpt_path if os.path.exists(ckpt_path) else None

    model_last = os.path.join(run_dir, "model_last.pt")
    if os.path.exists(model_last):
        return model_last

    candidates = sorted(
        [f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pt")],
        key=lambda x: int(x.split("_")[1].split(".")[0]) if x.split("_")[1].split(".")[0].isdigit() else -1,
    )
    if not candidates:
        return None
    return os.path.join(run_dir, candidates[-1])


def main():
    if args_cli.task not in gym.registry:
        gym.register(
            id=args_cli.task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
        )

    env_cfg = SpotRoughDepthEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed

    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if hasattr(args_cli, "video") and args_cli.video else None,
    )
    env = RslRlVecEnvWrapper(env)

    agent_cfg = SpotRoughDepthPPORunnerCfg()
    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations

    log_root = os.path.join(PROJECT_ROOT, "logs", "rsl_rl")
    new_log_dir = os.path.join(log_root, agent_cfg.experiment_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    runner_cfg = agent_cfg.to_dict() if hasattr(agent_cfg, "to_dict") else agent_cfg.__dict__
    runner = OnPolicyRunner(env, runner_cfg, log_dir=new_log_dir, device=env.device)

    if agent_cfg.resume:
        resume_path = _resolve_resume_path(
            log_root=log_root,
            experiment_name=agent_cfg.experiment_name,
            load_run=args_cli.load_run,
            checkpoint=args_cli.checkpoint,
        )
        if resume_path and os.path.exists(resume_path):
            print(f"[INFO] Loading model: {resume_path}")
            runner.load(resume_path)
        else:
            print("[ERROR] Resume requested but checkpoint was not found.")
            print(f"        load_run={args_cli.load_run}, checkpoint={args_cli.checkpoint}")
            sys.exit(1)

    print(f"[INFO] Training started — log: {new_log_dir}")
    runner.learn(num_learning_iterations=agent_cfg.max_iterations)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
