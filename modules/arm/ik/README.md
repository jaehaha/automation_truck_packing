# ik/ — 레일 + PiPER 배치 IK 실험
- 장착: PiPER 는 캐리지 프레임(x 레일, y 월드 −y, z 아래)에서 z 축 −90° 돌려 달려 있다 (단자가 오른쪽 벽). `fixed_rail/common.py` 의 `MOUNT_YAW_DEG` 가 J1 오프셋으로 반영하고 모델 `piper_base` 쿼터니언도 같다. `fixed_rail/` 의 cuRobo 결과(face_reach_*.npz, 포스터 표)는 **예전 장착(0°)** 기준이고 다시 돌리지 않았다; `unfixed_rail/test/rail_ik.npz` 는 회전 장착으로 다시 계산했다 (2026-12-02).
- `fixed_rail/`  레일 offset 을 고정해 두고 그 자리에서 6제약 IK 를 푸는 방식. offset sweep 실험과 결과 (2026-12-01).
- `unfixed_rail/` offset 을 고정하지 않는 설계 (`rail_compensated_ik_experiment.md`: x 제약을 뺀 5제약 IK 후 레일 위치 역산). `test/` 에 실험 (`rail_ik.py`), 결과, 뷰어 (`viewer.html`).
- `sim/` 5제약 IK + 레일 보상을 프로젝트 MuJoCo 시뮬 (`stacking.Stacker`) 에서 재생 (`demo.py` → `demo.mp4`, `demo.log`). MuJoCo 가 tcp 오차·충돌을 확인.
- `xyz/` 좌표 (X, Y, Z) mm 만 넣으면 5제약 IK → 레일 s 역산 → 이동. `planner.py` (계획, MuJoCo 없음) + `calib.json` (실물 보정값) + `manager/goto_xyz.py` (터미널: 명령 출력 / --sim / --real) + `goto.py` (독립 뷰어·슬라이더).
