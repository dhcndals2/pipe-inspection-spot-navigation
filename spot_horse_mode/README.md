# Spot Horse Mode (Sim-Only)

고속 주행을 위해 Spot 하드웨어/환경 파라미터를 공격적으로 올린 실험 폴더입니다.
실물 Spot과 동역학이 다를 수 있으며, 시뮬레이션 데모 목적 설정입니다.
현재 설정은 항상 평지(`flat only`)이며, 관측에 `height_scan` + `depth_features`를 포함합니다.

## Run

```bash
cd /workspace/isaaclab/my_work/spot_horse_mode
./run_train.sh -n 512 --max-iters 5000
```

```bash
cd /workspace/isaaclab/my_work/spot_horse_mode
./run_play.sh
```

## Logs

- `my_work/spot_horse_mode/logs/rsl_rl/spot_horse_mode/<run_name>/model_*.pt`
