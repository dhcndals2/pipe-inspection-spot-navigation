# TROUBLESHOOTING - spot_official_baseline

본 문서는 Spot 공식 태스크 기반 학습/재생 과정에서 발생한 이슈를 기록한다.
기준 시간대는 `KST(UTC+09:00)`다.

## 기록 규칙
- 최신 이슈를 문서 하단에 추가 (아래로 갈수록 최신)
- 원인은 `확정` 또는 `추정`으로 표기
- 해결 전이라도 우선 기록하고 후속으로 업데이트

템플릿:

```text
## [YYYY-MM-DD HH:MM KST] 이슈 제목
- 시간:
- 증상:
- 원인: (확정/추정)
- 조치:
- 결과:
- 다음 액션:
```

---

## [2026-03-26 11:02 KST] Spot 공식 분리 실험 폴더 초기 생성
- 시간: 11:02 KST (기록 기준, 근사)
- 증상: 기존 커스텀 로봇 학습 실패 원인 분리를 위한 기준선 환경이 필요했음.
- 원인: 확정. 자체 로봇은 보상 조정보다 물리/구조 이슈 가능성이 높아 A/B 기준이 필요.
- 조치:
  - `run_train.sh` 생성 (공식 `Isaac-Velocity-Flat-Spot-v0` 호출)
  - `run_play.sh` 생성 (공식 `Isaac-Velocity-Flat-Spot-Play-v0` 호출)
  - `README.md`, `AGENTS.md` 구성
- 결과: 완료.
- 다음 액션: Spot으로 baseline 학습 후, 에피소드 길이/종료율/속도 오차를 기준선으로 고정.

## [2026-03-26 07:13 KST] 로컬 train 스크립트 인자 불일치(`--max_iterations`)
- 시간: 07:13 KST (기록 기준)
- 증상: `run_train.sh --max-iters 1` 실행 시 `unrecognized arguments: --max_iterations` 오류 발생.
- 원인: 확정. `scripts/train_spot_default.py`에 `--max_iterations` 파서 인자가 누락되어 있었음.
- 조치:
  - `train_spot_default.py`에 `--max_iterations` 인자 추가
  - 값이 있으면 `agent_cfg.max_iterations`를 override 하도록 반영
- 결과: 해결. 동일 명령으로 1-iter 스모크 학습 성공 (`model_0.pt` 생성 확인).
- 다음 액션: 기본 smoke 명령을 템플릿화해 회귀 점검에 재사용.

## [2026-03-26 07:14 KST] play 스모크를 `timeout`으로 강제 종료 시 mutex assertion
- 시간: 07:14 KST (기록 기준)
- 증상: `timeout`으로 `run_play.sh`를 끊을 때 `carb.tasking::Mutex ... Recursion not allowed` assertion 출력.
- 원인: 추정. Isaac Sim 프로세스를 정상 종료 없이 강제 종료하면서 내부 락 정리가 깨짐.
- 조치:
  - play 자체 로딩/체크포인트 로드는 정상 확인
  - 강제 종료 대신 정상 종료(`Ctrl+C` 또는 앱 종료) 권장
- 결과: 부분해결(회피 가이드 반영).
- 다음 액션: 자동 테스트 시 play 종료는 강제 timeout 대신 안전 종료 루틴 사용.
