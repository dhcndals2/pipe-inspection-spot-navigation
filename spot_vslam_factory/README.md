# Spot VSLAM Factory Pipeline

파이프가 많은 공장 느낌 환경에서 Spot 기반 VSLAM + 내비게이션 파이프라인을 구성하기 위한 폴더입니다.

## 목표
- 공장형 USD 맵 생성(긴 복도 + 파이프/기둥 장애물)
- Isaac Sim/IsaacLab에서 카메라+IMU 데이터 브리지
- `isaac_ros_visual_slam`으로 pose 추정
- Nav2로 목표 좌표 자율주행

## 구성 파일
- `scripts/generate_factory_usd.py`: 공장형 맵 USD 자동 생성
- `scripts/run_generate_map.sh`: 맵 생성 실행
- `scripts/check_pipeline.sh`: ROS2/Isaac ROS 의존성 체크
- `scripts/run_vslam.sh`: Visual SLAM 실행 템플릿
- `scripts/run_nav2.sh`: Nav2 실행 템플릿
- `launch/spot_vslam_nav2.launch.py`: VSLAM+Nav2 통합 런치 템플릿
- `config/factory_world.yaml`: 맵/목표 좌표/토픽 기본값

## 빠른 시작
```bash
cd /workspace/isaaclab/my_work/spot_vslam_factory
./scripts/run_generate_map.sh
./scripts/check_pipeline.sh
```

## 주의
- 현재 워크스페이스에는 Isaac ROS 패키지가 기본 포함되어 있지 않을 수 있습니다.
- `run_vslam.sh`, `run_nav2.sh`는 설치 경로/토픽명에 맞춰 수정이 필요할 수 있습니다.

## 하이브리드 자율주행 (Horse + Rough)
- 스크립트: `scripts/play_hybrid_autonav.py`
- 실행: `./scripts/run_hybrid_autonav.sh`

기본 동작:
- 기본은 `pipe_follow` 모드 (오렌지 파이프 탐지/추적)
- `--control_mode waypoint`를 주면 웨이포인트 추종
- 높이 스캔 표준편차/전방 depth 중심거리로 roughness 판단
- 평탄하면 horse 정책, 거칠거나 장애물 근접 시 rough 정책으로 자동 전환

경로(웨이포인트) 설정:
- 기본 파일: `config/waypoints_factory.txt`
- 포맷: 한 줄에 `x y` 또는 `x,y`
- 예시 실행:
  - `./scripts/run_hybrid_autonav.sh --waypoints-file /workspace/isaaclab/my_work/spot_vslam_factory/config/waypoints_factory.txt`
  - `./scripts/run_hybrid_autonav.sh --waypoints "-62,0;-20,0;0,8;20,8;62,0"`

### 최신 학습 모델 복사(공장 폴더로)
```bash
cd /workspace/isaaclab/my_work/spot_vslam_factory
./scripts/sync_latest_models.sh
```
- 복사 위치:
  - `models/horse/<run_datetime>/model_<N>.pt`
  - `models/rough/<run_datetime>/model_<N>.pt`
- 체크포인트 파일명(`model_<N>.pt`)은 바꾸지 않고 유지합니다.
- `run_hybrid_autonav.sh`는 위 경로에서 최신 체크포인트를 자동으로 선택합니다.
