# TROUBLESHOOTING - four_foot_ssafy_best

본 문서는 학습/재생/환경설정 과정에서 발생한 문제를 간략히 기록하는 운영 로그다.
기준 현재 시각: 2026-03-26 10:45 KST (사용자 기준)

## 기록 규칙
- 새 이슈 발생 시 아래 템플릿으로 5~10줄 내 기록
- 원인은 `확정` 또는 `추정`으로 표기
- 해결 전이라도 먼저 기록하고, 후속 진행 시 같은 항목에 업데이트
- 시간 표기는 사용자 기준 시간대인 `KST(UTC+09:00)`를 사용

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

## [2026-03-25 16:30 KST] 속도 추종 보상이 실제 체감보다 과대
- 시간: 16:30 KST (기록 기준, 근사)
- 증상: `error_vel_xy`가 큰데도 `track_lin_vel_xy_exp` 보상이 높게 관측됨.
- 원인: 확정. 절대 오차 기반(`std=0.25 m/s`)은 저속 명령에서 관대하게 동작.
- 조치: `env.py`에 상대 오차 기반 `track_lin_vel_xy_rel_exp` 적용.
- 결과: 해결(명령 대비 추종률 중심 평가로 변경).
- 다음 액션: 로그에서 `error_vel_xy`와 `track_lin_vel_xy_exp` 상관 재검증.

## [2026-03-25 17:50 KST] Play에서 `get_observations` 언팩 에러
- 시간: 17:50 KST (기록 기준, 근사)
- 증상: `ValueError: not enough values to unpack (expected 2, got 1)`
- 원인: 확정. IsaacLab/RSL wrapper 버전에 따라 `env.get_observations()` 반환 형식이 `(obs, extras)` 또는 `obs`로 달랐음.
- 조치: `scripts/play.py`에서 tuple/단일 반환 모두 처리하도록 호환 코드 추가.
- 결과: 해결.
- 다음 액션: Play/Train 모두 wrapper 버전 변경 시 API 반환 형식 재확인.

## [2026-03-25 17:55 KST] Play 품질 저하(움직임 이상) - 추론 액션 처리 불일치
- 시간: 17:55 KST (기록 기준, 근사)
- 증상: Play에서 자세가 비정상이고 보행이 거의 안 나옴.
- 원인: 확정. 추론 시 불필요한 액션 clamp가 학습 시 정책 출력 분포와 불일치.
- 조치: `scripts/play.py`에서 수동 clamp 제거.
- 결과: 해결(정책 재생 일관성 개선).
- 다음 액션: Train/Play 경로에서 액션 후처리 차이가 생기지 않게 유지.

## [2026-03-25 18:00 KST] 발 끌림 보상 설계 누락
- 시간: 18:00 KST (기록 기준, 근사)
- 증상: 발을 끌고 가는 보행 패턴이 잦음.
- 원인: 확정. 기존 `feet_air_time`이 환경 버전 차이 시 fallback으로 우회되어 의도한 gait 유도가 약했음.
- 조치: `env.py`에 `custom_feet_air_time` 추가, `feet_slide` 패널티 및 `undesired_contacts_legs`(허벅지/종아리 접촉 억제) 추가.
- 결과: 해결(보상 항목 활성화 확인).
- 다음 액션: 초기 1k~3k iter에서 `Episode_Reward/feet_slide`, `Episode_Termination/*` 추세 확인.

## [2026-03-26 09:00 KST] `isaac-shared` 로그 삭제 실패
- 시간: 미기록 (사용자 보고 시점 기반, KST)
- 증상: 터미널/에디터에서 파일 삭제 실패.
- 원인: 추정. 파일 소유권(root), 마운트 권한, 또는 실행 중 프로세스 파일 잠금.
- 조치:
  - `ls -l`로 소유권 확인
  - 실행 중 프로세스 종료 후 재시도
  - 필요 시 소유권/권한 정리
- 결과: 미확정(환경별 상이).
- 다음 액션: 재발 시 실패 경로/오류코드와 함께 추가 기록.

## [2026-03-26 09:05 KST] `model_last.pt` 부재로 Play/Resume 혼선
- 시간: 09:05 KST (기록 기준, 근사)
- 증상: 특정 run에서 `model_last.pt`가 없어 checkpoint 선택 실패.
- 원인: 확정. 저장 정책상 `model_XXXX.pt`만 존재하는 run이 있음.
- 조치: `run_play.sh`에 `model_last.pt` 없을 때 최신 `model_*.pt` 자동 선택 로직 반영.
- 결과: 해결.
- 다음 액션: `run_resume.sh`도 필요 시 같은 fallback 로직 확장 검토.

## [2026-03-26 09:12 KST] 작은 로봇 스케일 대비 명령 속도 과도
- 시간: 09:12 KST (기록 기준)
- 증상: 기울어짐/끌림/비정상 보행 빈도 증가.
- 원인: 추정. 소형 바디 길이 대비 명령 속도/요레이트 범위가 공격적이었을 가능성.
- 조치: `env.py` command 범위를 축소 (`lin_vel_x/y`, `ang_vel_z`).
- 결과: 부분해결(추가 학습 관찰 필요).
- 다음 액션: 안정화 후 단계적으로 command range 확장.

## [2026-03-26 09:16 KST] 강제 종료 후 Isaac Sim mutex assertion
- 시간: 09:16 KST (로그 기준)
- 증상: timeout/강제 종료 테스트 후 `carb.tasking::Mutex` assertion 출력.
- 원인: 추정. 시뮬레이터가 정상 종료 훅 없이 끊기며 내부 락 상태 충돌.
- 조치: 장시간 테스트는 `timeout` 최소화, 가능하면 정상 종료(`Ctrl+C`, 앱 종료) 사용.
- 결과: 미해결(회피 가이드만 적용).
- 다음 액션: 동일 증상 반복 시 종료 시퀀스 스크립트 분리.

## [2026-03-26 10:02 KST] 보상 분배 재조정(선속도 추종 중심)
- 시간: 10:02 KST (기록 기준)
- 증상: 총 스텝 대비 선속도 추종 기여가 낮고, `alive/base_height` 기여가 상대적으로 큼.
- 원인: 추정. 보상 분배상 정책이 생존/자세 유지에 치우쳐 선속도 추종 압력이 부족.
- 조치: `env.py`에서 보상 리밸런싱 적용.
  - `alive`: `0.40 -> 0.20`
  - `track_lin_vel_xy_exp`: `2.0 -> 4.0`, `std_ratio`: `0.25 -> 0.20`
  - `track_ang_vel_z_exp`: `1.2 -> 1.0`
  - `base_height_exp`: `0.6 -> 0.25`
  - `feet_air_time`: `0.25 -> 0.15`
- 결과: 반영 완료, 문법 체크 통과.
- 다음 액션: 50~100 iter 후 `error_vel_xy`, `track_lin_vel_xy_exp` 추세 재평가.

## [2026-03-26 10:04 KST] 한쪽 발 들고 정지(방향만 추종) 보상 악용
- 시간: 10:04 KST (기록 기준)
- 증상: 걷기 대신 한쪽 발을 든 채 서서 방향(yaw)만 맞추는 행동이 관찰됨.
- 원인: 추정. 기존 `feet_air_time`이 선속도 추종 성공 여부와 충분히 결합되지 않아 exploit 여지 발생.
- 조치: `env.py`의 air-time 보상을 선속도 추종 게이트로 제한하고, 추종 실패/저속 정지에서 발을 드는 행동 패널티 추가.
  - `custom_feet_air_time`: `cmd_norm` + `rel_err` 게이트 적용, 음수 air-time 제거(clamp)
  - `custom_unnecessary_feet_air_penalty` 신규 추가
  - `RewardsCfg.unnecessary_feet_air` 신규 항목 추가(`weight=-0.10`)
- 결과: 반영 완료, 문법 체크 통과.
- 다음 액션: 로그에서 `Episode_Reward/unnecessary_feet_air`, `error_vel_xy`, `bad_orientation` 동시 추세 확인.

## [2026-03-26 10:05 KST] Play에서 체감 기울어짐 심함(로그 대비 불일치)
- 시간: 10:05 KST (기록 기준)
- 증상: 학습 로그의 자세 지표 대비 Play에서 몸체 기울어짐이 크게 보임.
- 원인: 추정. 평균 로그에서는 희석되지만, 정책이 여전히 롤/피치 편향 자세를 허용하는 구간 존재.
- 조치: `env.py`에서 기울기 억제 항목 강화.
  - `flat_orientation_l2`: `-4.0`으로 강화
  - `ang_vel_xy_l2`: `-0.20`으로 강화
  - `base_height_exp`: `weight 0.40`, `std 0.04`로 안정 자세 유도 강화
  - `termination_penalty`: `-7.0`으로 강화
  - `bad_orientation.limit_angle`: `0.55`로 강화
- 결과: 반영 완료, 문법 체크 통과.
- 다음 액션: 50~100 iter 후 `bad_orientation`, `flat_orientation_l2`, Play 영상 자세 재확인.

## [2026-03-26 10:22 KST] 2족 지지 기울어짐 대응 추가 조정
- 시간: 10:22 KST (기록 기준)
- 증상: 대각선 두 다리를 들고 버티다 기울어져 종료되는 패턴 지속.
- 원인: 추정. 종료 조건은 너무 빡세고, 발 들기 억제는 상대적으로 약해 탐색이 불안정.
- 조치: `env.py` 가중치/게이트 재조정.
  - `bad_orientation.limit_angle`: `0.55 -> 0.62` (종료 완화)
  - `termination_penalty`: `-7.0 -> -5.5`
  - `flat_orientation_l2`: `-4.0 -> -3.2` (과도한 초반 압박 완화)
  - `feet_air_time`: `0.15 -> 0.08`
  - `unnecessary_feet_air`: `-0.10 -> -0.25`
  - feet-air 게이트: `min_command_norm 0.10 -> 0.12`, `max_rel_err 0.45 -> 0.35`
- 결과: 반영 완료, 문법 체크 통과.
- 다음 액션: 30~80 iter에서 `bad_orientation`, `unnecessary_feet_air`, `mean_episode_length` 우선 확인.

## [2026-03-26 10:37 KST] 2족 지지 억제 재균형(패널티 폭주 완화)
- 시간: 10:37 KST (기록 기준)
- 증상: `unnecessary_feet_air` 패널티가 과도하게 커져 총 보상 급락, `bad_orientation` 종료율이 높게 유지.
- 원인: 추정. 발 공중시간 패널티가 누적형으로 너무 크게 작동해 학습이 눌림.
- 조치: `env.py` 재균형 조정.
  - `custom_unnecessary_feet_air_penalty`에 `grace_air_time`, `max_penalty_per_foot` 추가(clamp)
  - `unnecessary_feet_air` 가중치 `-0.25 -> -0.08`
  - `feet_air_time` `0.08 -> 0.05`, 게이트 강화(`max_rel_err_for_reward=0.30`)
  - `flat_orientation_l2` `-3.2 -> -3.6`, `ang_vel_xy_l2` `-0.20 -> -0.18`
  - `termination_penalty` `-5.5 -> -4.0`
  - `bad_orientation.limit_angle` `1.0 -> 0.72` (완화 유지 + 과도 기울기 억제)
- 결과: 반영 완료, 문법 체크 통과.
- 다음 액션: 30~80 iter에서 `unnecessary_feet_air` 절대값, `bad_orientation`, `time_out` 동시 확인.

## [2026-03-26 10:41 KST] 로봇 사이즈 기준 feet-air 수치 재보정
- 시간: 10:41 KST (기록 기준)
- 증상: 작은 로봇 대비 feet-air 임계시간/게이트가 과도해 보상은 거의 0, 패널티만 크게 작동.
- 원인: 추정. `threshold=0.4s`, 엄격한 오차 게이트 조합이 소형 보행 주기와 맞지 않음.
- 조치: `env.py` feet 관련 수치 완화/재보정.
  - `feet_air_time`: `weight 0.05 -> 0.03`, `threshold 0.4 -> 0.12`, `min_command_norm 0.12 -> 0.08`, `max_rel_err_for_reward 0.30 -> 0.45`
  - `unnecessary_feet_air`: `weight -0.08 -> -0.015`
  - 불필요 발들기 파라미터 완화: `max_rel_err_for_air 0.40 -> 0.70`, `grace_air_time 0.06 -> 0.10`, `max_penalty_per_foot 0.20 -> 0.08`
- 결과: 반영 완료, 문법 체크 통과.
- 다음 액션: 30~80 iter 후 `feet_air_time`이 0에서 벗어나는지와 `unnecessary_feet_air` 절대값 감소 여부 확인.

## [2026-03-26 10:44 KST] 직진 구간 대각선 트롯 보상 추가
- 시간: 10:44 KST (기록 기준)
- 증상: 대각선 동기(트롯 위상)를 직접 유도하는 보상 부재.
- 원인: 확정. 기존 발 보상은 공중시간/패널티 중심이라 FR+RL / FL+RR 위상 제어가 간접적.
- 조치: `env.py`에 `custom_trot_diagonal_on_forward` 추가 및 RewardTerm 연결.
  - 직진 명령(`cmd_x`)에서만 활성화되도록 게이트 적용
  - 대각선 페어 일치 + 두 그룹 반위상 + 2발 지지 근접성(`num_contacts≈2`)을 함께 보상
  - `trot_diagonal_forward` 가중치 `0.20` 추가
- 결과: 반영 완료, 문법 체크 통과.
- 다음 액션: 로그에서 `Episode_Reward/trot_diagonal_forward` 생성/추세 확인.

## [2026-03-26 11:00 KST] 자체 제작 하드웨어 구조 이슈 가능성 재평가
- 시간: 11:00 KST (기록 기준, 근사)
- 증상: 보상 가중치를 반복 조정해도 Play에서 기울어짐/전복/비정상 보행 패턴이 지속됨.
- 원인: 추정. 보상 이전 단계(기본 물리 안정성)에서 불안정성이 관찰되어, 자체 제작 URDF의 충돌/관성/관절축/기구 구조 영향 가능성이 큼.
- 조치:
  - 정책 없이 `zero-action` 안정성 점검 수행
  - 결과 예시: `official term_count=8/600step`, `rough term_count=3/600step` (둘 다 전복 종료 발생)
  - 원인 분리를 위해 Spot 공식 태스크 기반 분리 실험 폴더(`spot_official_baseline`) 신규 구성
- 결과: 부분확정(구조/물리 이슈 가능성 높음, Spot 기준선 비교 진행 필요).
- 다음 액션:
  - Spot 기준선에서 정상 보행/계단 학습 가능 여부 확인
  - 이후 기존 로봇 URDF의 충돌 단순화, 초기자세, 관절축/관성 재검증

---

## 상시 체크(요약)
- 학습 시작 직후 reward term이 의도대로 활성화되었는지 Manager 테이블로 확인
- `Episode_Termination/bad_orientation`, `illegal_contact` 급증 시 보상/초기자세/명령범위 우선 점검
- Play와 Train의 observation/action 처리 경로가 동일한지 확인
