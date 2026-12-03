# xyz — 좌표만 넣으면 이동 (시뮬 · 실물)

월드 접촉면 좌표 (X, Y, Z) [mm] → 5제약 IK → 레일 위치 s 역산 → 삽입 경로. 흡착컵 tcp 가 그 점에 +x 를 보고 닿는다. 상자는 들지 않는다.

| 파일 | 역할 |
|---|---|
| `planner.py` | MuJoCo 없는 계획기. `plan(X, Y, Z, calib, log) → (s_mm, rows_deg)`; `check_path(free, waypoints)` 충돌 검사. `python planner.py X Y Z [--sim]` 은 계획만 출력 |
| `calib.json` | **실물 보정값** — 실험하며 고친다. `base_x0_mm` 130 = 레일 0 에서 베이스 월드 x (베이스 x = 130 + s), `base_y_mm`, `base_z_mm`, `tcp_mm` 160, `rail_mm` 창 (윗값 830: mv_pos 자세로 레일을 탈 때 흡착컵이 내부 가벽(x 1261, 실측 깊이 1220)에 닿지 않는 최대. 계산식은 calib.json `note_rail` — base_x0·tcp 를 고치면 다시 계산), `pre_mm`, `step_mm` |
| `../../../../manager/goto_xyz.py` | 터미널 진입점. 계획·명령 출력 / `--sim` 뷰어 / `--real` 실물 (레일 아두이노 + 팔 CAN) |
| `goto.py` | 독립 시뮬 (뷰어 + 슬라이더 패널, 또는 영상) |

## 실물로 보내기 (gui.py 는 안 건드림 — 터미널에서 manager/goto_xyz.py)
```bash
python manager/goto_xyz.py 1095 130 120                              # 계획 + 보낼 명령 출력만 (아무 신호도 안 보냄)
python manager/goto_xyz.py 1095 130 120 --sim                        # MuJoCo 뷰어에서 시뮬 (모델값)
python manager/goto_xyz.py 1095 130 120 --real --port /dev/ttyACM0   # 실물: 레일(아두이노 MOVE s, DONE 대기) → 팔(PiPER CAN)
#   --can can0  --speed 30 (deg/s)  --no-rail (레일은 직접 놓고 팔만)  --no-check (시뮬 충돌 검사 생략)
```
출력 예 (`보낼 명령:` 아래가 실제로 보내는 것):
```
[xyz] 채택 접촉x +390.3 mm, s = 575 mm, 삽입 9 행, 관절 점프 최대 1.3°
[xyz] 보낼 명령:
    아두이노(/dev/ttyACM0): MOVE 574.676  → DONE 대기
    PiPER(can0) _move_real pre-place: [56.5, 77.0, -102.2, -71.6, 61.5, 55.1] deg
    PiPER(can0) _move_real 삽입 (경로 8 행, 한 번에): [...] → … → [47.1, 81.9, -106.7, -65.2, 53.8, 51.9]
```
- 실물 순서: 계획 → 명령 출력 → 팔 enable → `Stacker.free` 로 경로(레일 도착 후 팔 이동 + 삽입) 검사 → 아두이노 MOVE → DONE 대기 → `skills._move_real` 로 pre-place → 삽입 8 행을 경로 하나로 (행마다 따로 부르면 5 mm 마다 멈춰 뚝뚝 끊긴다: 모의 시계로 3.6 s → 0.8 s).
- 해가 없거나 검사에 걸리면 **아무 신호도 보내지 않는다**. 팔은 어느 자세에서든 출발한다 (mv_pos 확인 없음 — 지금 자세로 레일이 가는 구간은 검사하지 않는다). 돌아오기는 기존 mv_pos (GUI arm 화면).
- 레일은 미리 INITIALIZE 돼 있어야 한다 (GUI Rail 화면 Initialize, 0 = 투입 쪽 끝). GUI 가 같은 포트를 잡고 있으면 먼저 놓는다.
- 시뮬 검사는 실물 좌표를 모델 좌표로 옮겨서 한다 (점 x +80 = 210 − base_x0, 레일 +12.5 = tcp 차이). 모델 레일 범위 밖이면 거부 (`--no-check` 로 생략).
- 이동 구간(mv_pos → pre-place) 은 관절 보간이지 경로 계획이 아니다.

## 좌표계 보정 (실측으로 calib.json 고치기)
(X, Y, Z) 로 간 뒤 흡착컵 접촉면 중심을 컨테이너 좌표로 실측해 (X', Y', Z') 를 넣는다. 월드 = 베이스 + 팔(평행이동) 이라 실측 − 명령 차이를 `base_x0_mm`/`base_y_mm`/`base_z_mm` 에 그대로 더한다 (`planner.calibrate`). 보정 뒤 X' 를 명령하면 같은 (s, 관절행) 이 나온다. 이력은 calib.json `history` 에 남는다.
```
python manager/goto_xyz.py 1095 130 120 --measured 1101 127 118      # 움직이지 않고 calib.json 만 고친다
```
- 한 점이면 평행이동 3개만 잡는다. X 는 base_x0 와 tcp 를 구분 못 하므로 base_x0 만 고친다 (tcp 는 컵 길이를 직접 재서).
- 레일 스케일·레일 yaw 틀어짐은 못 잡는다: s 가 다른 두 점을 재서 오차가 s 에 따라 변하면 그것이다.
- 컵이 눌리면 X 가 몇 mm 들어가 보이니 공중(상자 없는 자리) 에서 재는 게 정확하다.

## 독립 시뮬
```bash
~/miniconda3/envs/capstone2/bin/python modules/arm/ik/xyz/goto.py --view                                  # 뷰어 + 슬라이더 패널 (X/Y/Z 드래그 → 빨간 점, "이동" 버튼)
MUJOCO_GL=egl ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/xyz/goto.py 1095 130 120 990 280 190   # → goto.mp4, goto.log
python manager/goto_xyz.py 1095 130 120            # calib.json 으로 계획만 (움직이지 않음)
```

## 확인한 것 (시뮬, 모델값 — PiPER 90° 회전 장착, 2026-12-02 재계산)
| 점 (X, Y, Z) mm | s [mm] | tcp 오차 (MuJoCo) | 비고 |
|---|---|---|---|
| 1095, 130, 120 | 481 | 0.09 mm | 충돌 검사 통과 |
| 990, 280, 190 | 666 | 0.09 mm | |
| 1095, 130, 90 | — | — | 해 없음 (후보 6개 모두 삽입 경로 끊김) → 움직이지 않음. Z 90 은 벽 검사 경계(바닥 50 mm) 라 불안정 |

`calib.json` (x0 130, tcp 160) 으로 계획한 실물값과, 그것을 모델 좌표로 옮겨 (당시 식 X_sim = X + 80, s_sim = s + 12.5 — 지금 _to_sim 은 X 그대로, s_sim = s + base_x0 − 210 + tcp − 147.5) MuJoCo 에서 본 결과 — 관절행은 모델값과 같다 (x 는 레일이 흡수):

| 점 (X, Y, Z) mm | 실물 s [mm] | 모델 tcp 오차 (옮긴 점 기준) | mv_pos 에서 출발한 경로 검사 |
|---|---|---|---|
| 1095, 130, 120 | 549 | 0.09 mm | 통과 |
| 990, 280, 190 | 733 | 0.09 mm | 통과 |
| moves_tmp.json 10점 (X 1135) | 456 ~ 659 | — | 10/10 통과 (레일 s 에 둔 채 mv_pos→pre-place→삽입) |

- 안 본 것: **실물 경로는 돌려 보지 못했다** (CAN·아두이노 없음). 가짜 팔·아두이노로 순서(enable → 검사 → MOVE → DONE → 관절 행 9개)와 mv_pos 거부만 확인. 자기 충돌은 scipy IK 가 보지 않는다 (Stacker 모델 충돌 검사에 걸리는 범위만). 가까운 lookup 칸 하나만 seed 로 쓴다.
- `--view` 패널은 tk 이벤트를 스크립트로 넣어 확인, 마우스 조작은 직접 안 해 봄. 종료는 os._exit (뷰어 정리 중 코어 덤프 회피).
