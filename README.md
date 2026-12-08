# Pipe Inspection Robot: Spot Navigation + Vision Grasping

**4족 로봇이 공장을 정찰하다 부서진 파이프를 찾으면, 로봇팔이 맞는 교체 파이프를 카메라로 인식해 집고 결과를 보고하는 시스템** (SSAFY 프로젝트, 2026-03–04)

A quadruped patrols a pipe factory; when it finds a broken pipe, a robot arm picks the matching replacement pipe using a camera and OpenCV and reports whether the grasp succeeded.

<p align="center">
  <img src="media/arm_pipe_grasp.gif" width="54%" alt="Vision-based pipe grasping">
  <img src="media/spot_p2p_nav.gif" width="44%" alt="Spot point-to-point navigation">
</p>
<p align="center"><sub>카메라 기반 파이프 인식·파지 (2배속) · Spot point-to-point 주행 (6배속)</sub></p>

## 🎬 영상

<table>
<tr>
<td align="center" width="50%"><a href="https://youtu.be/NwCqFhz5wDg"><img src="https://img.youtube.com/vi/NwCqFhz5wDg/hqdefault.jpg" width="100%" alt="단안 카메라 비전 기반 로봇팔 파지"></a><br>단안 카메라 비전 기반 로봇팔 파지</td>
<td align="center" width="50%"><a href="https://youtu.be/TTipvfklD_Y"><img src="https://img.youtube.com/vi/TTipvfklD_Y/hqdefault.jpg" width="100%" alt="Spot 강화학습 보행 + 험지 맵 point-to-point 주행"></a><br>Spot 강화학습 보행 + 험지 맵 point-to-point 주행</td>
</tr>
<tr>
<td align="center" width="50%"><a href="https://youtu.be/6cRIZc5KyyI"><img src="https://img.youtube.com/vi/6cRIZc5KyyI/hqdefault.jpg" width="100%" alt="Spot 강화학습 시뮬레이션: 계단 10 cm"></a><br>Spot 강화학습 시뮬레이션: 계단 10 cm</td>
</tr>
</table>

<sub>썸네일을 누르면 YouTube에서 재생됩니다.</sub>

> 로봇팔 파지 코드 추가 예정

## 시스템 흐름

```text
4족 로봇 정찰 (point-to-point 자율주행)
   ▼
부서진 파이프 감지
   ▼  통신
로봇팔: 일반 카메라 + OpenCV로 파이프 모양 인식 → 맞는 파이프 파지
   ▼  통신
파지 성공 / 실패 보고
```

## 담당 역할

- **Spot point-to-point 자율주행 (본인):** Isaac Sim 공장 맵에서 학습한 Spot 보행 정책 위에 waypoint 기반 경로 추종을 붙였습니다.
- **로봇팔 파이프 인식·파지 (본인):** OpenCV로 파이프 모양을 구분하고 파지 결과를 통신으로 보냅니다. (코드 추가 예정)
- **소형 4족 로봇 RL (팀):** STS3215 서보 기반 4족 로봇의 험지 보행 강화학습.

## 구성

| 경로 | 내용 |
|---|---|
| `spot_vslam_factory/` | 파이프 공장 USD 맵 자동 생성, waypoint 자율주행(`play_hybrid_autonav.py`, `nav2_like_planner.py`), Isaac ROS VSLAM·Nav2 실행 스크립트 |
| `spot_official_baseline/` | IsaacLab 공식 Spot 보행 설정(평지, 험지+depth) 재현 |
| `spot_horse_mode/` | 고속 주행용으로 파라미터를 키운 Spot 보행 실험 (height scan + depth 관측) |
| `team_quadruped_rl/` | 팀 소형 4족 로봇(STS3215 12개, BNO IMU) 험지 보행 RL과 학습 요약(`rl_training_summary.md`) |

## 기술 스택

IsaacLab, Isaac Sim, RSL-RL (PPO), Isaac ROS Visual SLAM, ROS 2 Nav2, OpenCV, Python
