# spot_official_baseline

IsaacLab / Isaac Sim에서 제공되는 공식 Spot 기본 설정을
이 폴더에 복사해 확인/실행하기 위한 분리 실험 폴더입니다.

## 위치
- 폴더: `/workspace/isaaclab/my_work/spot_official_baseline`
- 학습 로그: `/workspace/isaaclab/logs/rsl_rl/spot_flat`

## 기본 설정 파일(복사본)
- 환경 설정: `/workspace/isaaclab/my_work/spot_official_baseline/env_spot_default.py`
- PPO 설정: `/workspace/isaaclab/my_work/spot_official_baseline/rsl_rl_cfg_spot_default.py`
- 학습 스크립트: `/workspace/isaaclab/my_work/spot_official_baseline/scripts/train_spot_default.py`
- 재생 스크립트: `/workspace/isaaclab/my_work/spot_official_baseline/scripts/play_spot_default.py`

## 빠른 시작
```bash
cd /workspace/isaaclab/my_work/spot_official_baseline
./run_train.sh
```

## 학습 옵션 예시
```bash
# 환경 수/iter 제한
./run_train.sh -n 1024 --max-iters 5000

# viewer 모드 디버그
./run_train.sh -n 64 --no-headless --run-name debug
```

## 학습된 모델 재생
```bash
cd /workspace/isaaclab/my_work/spot_official_baseline
./run_play.sh
```

```bash
# 특정 런/체크포인트
./run_play.sh -r 2026-03-26_12-00-00 -c model_500.pt --real-time
```

## 참고
- 첫 실행 시 Spot 자산을 Nucleus에서 불러오면서 초기 로딩 시간이 길 수 있습니다.
- 이 폴더는 기존 `four_foot_ssafy_best` 코드/설정에 영향을 주지 않습니다.
