# four_foot_ssafy_best

Sim-only standing 비교에서 가장 안정적이었던 `sim_opt` USD를 기본 모델로 사용하는 학습 폴더입니다.

## Base model
- USD: `/workspace/isaaclab/my_work/four_foot_ssafy_best/usd_sim_opt/robot_no_jetson_sim_opt.usd`
- URDF source: `/workspace/isaaclab/my_work/four_foot_ssafy_best/robot_no_jetson_sim_opt.urdf`

## Run training
```bash
cd /workspace/isaaclab/my_work/four_foot_ssafy_best
./run_train.sh
```

## Resume training
```bash
cd /workspace/isaaclab/my_work/four_foot_ssafy_best
./run_resume.sh
```

```bash
# 특정 run/checkpoint에서 이어서 학습
./run_resume.sh -r 2026-03-25_05-05-49 -c model_400.pt -n 64 --headless
```

## Optional: force a different USD
```bash
export FOUR_FOOT_USD_PATH=/absolute/path/to/other.usd
./run_train.sh
```

## Core files
- `env.py`
- `robot_cfg.py`
- `scripts/train.py`
- `scripts/rsl_rl_cfg.py`

## Play trained policy
```bash
cd /workspace/isaaclab/my_work/four_foot_ssafy_best
./run_play.sh
```

```bash
# 특정 run/checkpoint 재생 (GUI)
./run_play.sh -r 2026-03-25_05-05-49 -c model_1000.pt --no-headless -n 1
```

```bash
# 헤드리스 재생
./run_play.sh -r 2026-03-25_05-05-49 -c model_1000.pt --headless -n 8
```
