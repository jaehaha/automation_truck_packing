# 인수인계 — 레일 offset × y-z 면 IK 실험 (2026-12-01)

새 세션에서 이어서 할 때: 이 파일 → `README.md` → `rail_compensated_ik_experiment.md` (사용자가 준 문서, 아래 요약) 순서로 읽는다.

## 지금까지 한 것 (전부 계산, 실물 미검증)
- `modules/arm/ik/fixed_rail/`: 레일 offset(접촉면 x − 베이스 x)을 고정하고 적재 구역 y-z 단면(480 × 568 mm, 20 mm 격자)의 각 칸에
  흡착컵 축이 +x(안쪽)를 향하는 자세로 IK가 풀리는지 훑었다. cuRobo(`skills.solve_ik`와 같은 설정, 자기 충돌만) + 벽 안쪽 검사(팔꿈치·손목·플랜지 반지름 40 mm 구, 여유 2 mm) + scipy 독립 검산.
  - `common.py` 치수·목표 자세·numpy FK(piper_sdk와 일치)·벽 검사 / `face_reach.py` 본체(roll 0/90/180/270 넷) / `face_reach_roll0.py` roll 0° 고정 + 손목 한도(|J4|,|J6| ≤ flip) / `cross_check.py` 검산 / `plot_points.py`, `build_viewer.py` 그림·뷰어
  - 결과: `face_reach_x+.{log,csv,npz,png}`, `face_reach_roll0*.log/npz`, `cross_check_x+*.log`
- `face_viewer.html`: 슬라이더 뷰어 (브라우저/VSCode Integrated Browser로 열면 됨). offset별 점 그림 png는 `plot_points.py`, `face_reach_roll0.py`로 이 폴더에 다시 만든다.

## 결론 (벽에서 40 mm 안쪽 546칸 기준)
- offset 하나로는 면 전체 불가: 최고 +525 mm에서 90%. 바닥 줄(높이 40~60)은 +350~+450만, 맨 위(높이 520)는 +575 이상만 됨.
- 가장자리 80 mm를 빼면 +525/+550에서 100%. offset 둘(+450, +575)이면 100%. 어느 offset으로도 안 되는 칸 0.
- face-normal 자세가 풀리는 플랜지 x는 베이스 기준 +350 ~ +700 mm뿐 → 레일 0~1000이라 접촉면은 월드 X ≥ 210 + offset. 입구 쪽 X < 0.56 m는 어떤 방법으로도 이 자세로 못 닿는다 (바닥 줄은 X ≥ 0.56~0.66, 맨 위 줄은 X ≥ 0.785).
- roll 0°(플랜지 x축 위) 고정 + |J4|,|J6| ≤ 90°: 결과 동일(89%). 60°면 69%, 45°면 53%이고 45°에서는 바닥 줄 전부 불가. 손목 각은 ±90까지 연속으로 퍼져 "정상/뒤집힘" 두 묶음으로 갈리지 않는다.
- 공구 아래 방향은 이 면에서 최대 4%.
- 검산: cuRobo가 못 푼 칸 중 scipy가 푼 것은 offset마다 0~4칸(위쪽 경계).

## 다음 작업 (사용자 문서 `rail_compensated_ik_experiment.md` 방식) — 아직 구현 안 함
문서 방식 = x 제약을 빼고 (y, z, R) 5제약 IK → `s = x_g − 0.21 − p0x(q)`로 레일 위치 역산. 우리가 한 offset sweep이 문서의 baseline(레일 grid 25 mm + 6제약 IK)이다.
제안한 순서 (`tmp/rail_ik/`에 별도 모듈, 기존 코드 보존):
1. cuRobo URDF(`modules/arm/curobo/piper.urdf`, `piper.yml`)에 world→base_link prismatic joint를 추가해 7-DoF 6제약 IK로 정답지 생성 (문서 option 3, 제일 짧음).
2. `common.fk` + 수치 Jacobian으로 5제약 DLS(multi-start) 구현, s 역산, 0~1 m 밖은 폐기(clamp 금지), 1과 비교.
3. 실험 A(FK/Jacobian 검증) → B(목표 X = 0.56, 0.66, 0.785, 0.91, 1.04, 1.241; y 0.04–0.52, z 0.052–0.62; roll 0° 고정; 실패를 rail/joint/collision/nonconvergence로 분류) → C(baseline = 기존 sweep + 10 mm 세분화, 커버리지·시간 비교) → D(고정 s에서 pre-place −40 mm → +x 삽입 → 놓기 → −x 후퇴 연속 IK, MuJoCo 충돌(`modules/arm/model/manibox_modified.xml`, 든 박스 geometry 부착)).
4. 비용 C(q) = 조작성(최소 특이값) 우선, 레일·관절 이동량은 처음엔 0.
먼저 정할 것: 적재 영역 X 범위(1200 vs 830 설정, `GUIDE_motion.md` vs `README_buffer.md`), roll 고정 방법(집을 때 박스 방향이 roll 0°가 되게), 손목 각 한도.

## 좌표·치수 (모델값, 실측 아님)
PiPER base_link: 레일 축 = +x(안쪽), +z = 아래(천장 거꾸로 장착). 베이스@레일0 = 월드 (0.21, 0.28, 0.672). 바닥판 = 장착면 620 mm 아래, 적재 높이 568, 폭 480(베이스가 가운데). 플랜지→흡착컵 160 mm(플랜지 +z). 관절 한계 `arm.JOINT_LO/HI`.

## 환경
`~/miniconda3/envs/capstone2/bin/python` (cuRobo 0.9.0, GPU). `face_reach.py` ~20 s, `cross_check.py` 수 분(CPU 32코어). 스크립트는 `modules/arm/ik/fixed_rail/` 안에서 `import common`하므로 그 폴더에서 실행하거나 `sys.path`에 추가.

## 그 외 이 세션에서 한 것
- `modules/camera/camera_config.json` overview 장치 키를 D435 depth(`if00|0`)에서 RGB(`if03|0`, /dev/video6)로 고침 (GUI 카메라 연결 안 되던 원인).
- 커밋은 하나도 안 했다. `modules/arm/ik/`는 untracked.

## 레일 비고정 설계
`../unfixed_rail/README.md` (설계·비교 메모), `../unfixed_rail/test/` (실험 결과 — 커버리지는 fixed 합집합과 같고, 해 선택에 삽입 여유를 넣어야 pre-place 가 된다).
