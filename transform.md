# ManiBox PiPER 좌표 변환

PiPER의 관절각 6개와 레일 위치로 흡착컵 접촉점(TCP)의 자세를 구하는 순기구학(FK)은 [modules/transform/manibox_fk.py](modules/transform/manibox_fk.py#L44)에 구현했다. 이 파일에서 트레일러 기준의 베이스, 플랜지, 흡착컵 변환 행렬을 계산한다.

## 구현 위치

| 파일 | 역할 |
|---|---|
| [modules/transform/manibox_fk.py](modules/transform/manibox_fk.py) | `pose_matrix()`는 위치와 RPY로 4×4 행렬을 만든다. `mdh_matrix()`는 PiPER 관절 하나의 수정 DH 행렬을 만든다. `forward_kinematics()`는 이 행렬들을 곱해 전체 자세를 계산한다. |
| `pipeline/settings/manibox_fk_config.json` | 장착 위치와 회전, 레일 축과 범위, 공구 길이, PiPER 수정 DH 상수의 기본 설정 경로다. `load_config()`가 이 파일을 읽는다. |
| [modules/arm/plan_cartesian_test.py](modules/arm/plan_cartesian_test.py#L70) | `Planner.fk()`가 TCP 행렬을 계산한다. 연속 테스트의 [경로 계획기](modules/arm/plan_tcp_sequence.py)도 같은 `Planner`를 이용한다. |
| [modules/arm/run_cartesian_test.py](modules/arm/run_cartesian_test.py#L398) | 실물 테스트의 관절·레일 피드백으로 TCP를 다시 계산해 도착 위치와 컵 방향을 확인한다. [5개 연속 실행기](modules/arm/run_tcp_sequence.py)도 이 실행 코드를 공유한다. |
| [pipeline/settings/build_fk_preview.py](pipeline/settings/build_fk_preview.py#L64) | JSON 설정과 `manibox_fk_preview.js`의 브라우저용 FK를 HTML에 포함한다. 기본 미리보기는 `manibox_fk_preview.html`, 5개 목표 미리보기는 `manibox_5_goal_preview.html`이다. |

[modules/arm/arm.py](modules/arm/arm.py#L57)의 `RealArm`은 실물 백엔드용 인터페이스 자리다. 현재 연속 테스트에서 CAN 관절각을 읽는 클래스는 [run_cartesian_test.py의 `PiperArm`](modules/arm/run_cartesian_test.py#L87)이고, 행렬 계산은 `manibox_fk.py`에 맡긴다.

## 행렬을 만드는 순서

`T_A_B`는 B 기준으로 표현한 점을 A 기준으로 옮기는 4×4 동차 변환 행렬이다. 점을 열벡터 `[x, y, z, 1]`로 놓고 행렬을 왼쪽에서 곱한다.

```text
T_CF_TCP = T_CF_base(rail_m) @ T_base_flange(q1, …, q6) @ T_flange_TCP
```

- `T_CF_base`는 레일 0의 베이스 중심에 레일 이동량을 더하고, 천장 장착 회전을 적용한다.
- `T_base_flange`는 각 관절의 수정 DH 행렬을 J1부터 J6까지 차례대로 곱한 결과다. 설정의 관절별 각도 오프셋을 반영한다.
- `T_flange_TCP`는 플랜지 로컬 `+Z` 방향으로 160 mm 이동한 자세다.

`forward_kinematics(joint_rad, rail_m)`의 입력 단위는 rad와 m다. 반환값의 `base`, `flange`, `tcp`와 `links`의 각 원소는 트레일러 기준 4×4 행렬이다. `tcp[:3, 3] * 1000`으로 흡착점의 XYZ를 mm로 읽고, `tcp[:3, 2]`로 공구의 `+Z` 방향을 읽는다. 연속 테스트에서 수직 아래는 트레일러 `−Z`, 수평 안쪽은 `+X`다.

## 좌표계와 장착 기준

| 항목 | 현재 FK 기준 |
|---|---|
| 트레일러 원점 | 문에서 봤을 때 입구 오른쪽 모서리의 바닥판 윗면 |
| 축 | `+X`는 입구에서 안쪽, `+Y`는 오른쪽에서 왼쪽, `+Z`는 위 |
| 레일 0의 베이스 장착면 중심 | 트레일러 `(210, 280, 620) mm`. X·Y는 설계값이고 높이 620 mm는 실측값이다. 레일이 움직이면 X만 증가한다. |
| 베이스 장착 회전 | 모델에서 `Rx(180°)`를 적용했다. 포트는 트레일러 `−X` 방향이다. 포트 방향과 제조사 베이스 좌표축의 대응은 실물 확인이 필요하다. |
| 흡착컵 | 플랜지에서 컵 접촉면까지 실측 160 mm. 플랜지 로컬 `+Z`와 동축이며 컵이 눌리지 않은 상태로 모델링했다. |
| PiPER 관절 모델 | 당시 설치된 `piper_sdk 0.6.2`의 수정 DH와 `dh_is_offset=1`을 적용했다. |

5개 목표 HTML의 **적재 공간 좌표**는 트레일러 축 방향을 유지하고 원점만 `(41, 40, 0) mm` 옮긴다. 트레일러 `(600, 300, 0) mm`는 HTML에서 `(559, 260, 0) mm`로 표시된다. 실물 시퀀스에 입력하는 목표는 트레일러 좌표다. 적재 공간의 설계 범위는 [1,200 × 480 × 568 mm](modules/packing_algorithm/GUIDE_motion.md#L41)다.

[기존 `modules/transform/transform.py`](modules/transform/transform.py#L66)에는 MuJoCo 월드·로봇 좌표·레일·카메라 사이의 범용 변환과 별도 보정값이 들어 있다. PiPER FK용 장착 위치와 레일 원점은 위 JSON 설정을 참조한다. 적재 알고리즘의 [`pack_env.py`](modules/packing_algorithm/pack_env.py#L82)는 구획 안쪽 모서리를 기준으로 X·Y가 반대인 자체 좌표를 사용한다.

## 현재 작업 트리에서 확인한 파일

FK Python 구현과 HTML 빌더는 있다. 문서 작성 시점에는 기본 설정 JSON, `manibox_fk_preview.js`, HTML 템플릿과 생성된 미리보기 HTML이 `pipeline/settings/`에 없다. 기본 설정으로 FK를 실행하려면 설정 JSON이 필요하고, 미리보기를 재생성하려면 JS와 템플릿도 필요하다. 현재 PC의 `/tmp/manibox_5_goal_before_bounds.json`에 이전 설정이 `config_used`로, `/tmp/manibox_motion_engine.cjs`에 브라우저용 계산 코드가 남아 있다.
