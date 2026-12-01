# 레일 비고정 IK 실험 결과 (2026-12-01, 계산만, 실물 미검증)

`rail_compensated_ik_experiment.md` 방식: x 제약을 뺀 5제약 IK (y, z, 회전) 를 풀고 레일 위치를 s = X − 210 − 접촉면x(q) 로 역산한다.
결과 보기: **`viewer.html`** (브라우저/VSCode Integrated Browser). 표: `rail_ik.log`. 칸별 값: `rail_ik.csv`, `rail_ik.npz`. 설정: `settings.json`.

```bash
~/miniconda3/envs/capstone2/bin/python modules/arm/ik/unfixed_rail/test/rail_ik.py                # 전체 (32 코어 약 16 분)
~/miniconda3/envs/capstone2/bin/python modules/arm/ik/unfixed_rail/test/rail_ik.py --select-only  # X 별 선택만 다시 (약 20 초)
~/miniconda3/envs/capstone2/bin/python modules/arm/ik/unfixed_rail/test/build_viewer.py           # viewer.html 다시 만들기
```

## 어떻게 풀었나
- 5제약 해는 목표 X 에 무관하므로 칸 (y 25 × 높이 31 = 775) 마다 한 번만 푼다 (문서 §9 lookup). 시작점 40 개 scipy least squares (관절 한계 = bounds), 수렴 1 mm / 0.5°.
- 찾은 해마다 접촉면 x 를 25 mm 씩 옮기며 6제약으로 이어 풀어 (null-space 1차원 자유도 탐색) 해 곡선을 −300 ~ +700 격자에 채운다. 격자점마다 벽 안 (fixed_rail/common.inside_walls) 여부와 σ_min (회전행 가중 l = 0.25 m 한 6×6 Jacobian 최소 특이값) 을 둔다.
- 목표 X 마다 s ∈ [0, 1000] 인 격자점 중 벽 안 해를 후보로, **−50 mm 격자점도 되는 것 (삽입 여유) 을 우선**하고 σ_min 최대를 고른다. 창 안에 격자점이 없으면 창 경계에서 다시 푼다 (ok_edge).
- 고른 (s, q) 에서 레일을 고정하고 접촉면 −40 mm (pre-place) 를 이어 풀어 관절 점프를 본다 (실험 D 기구학 부분).
- roll 0° 고정 (플랜지 x 축 위). 자세는 공구축 = 월드 +x (y-z 면에 수직).

## 결과 (벽에서 40 mm 안쪽 546 칸, X = 흡착 접촉면 월드 X, 상자 중심 아님)
| 접촉면 X [mm] | unfixed 커버 | fixed roll 0 합집합 (cuRobo, 레일 창) | unfixed 만 / fixed 만 | 안 되는 이유 | pre-place −40 mm 같은 레일에서 됨 | s 중앙값 |
|---|---|---|---|---|---|---|
| 560 | 78.8% | 77.3% | 8 / 0 | rail 116 | 261/430 | 25 |
| 660 | 88.8% | 84.6% | 23 / 0 | rail 61 | 456/485 | 75 |
| 785 | 100% | 100% | 0 / 0 | — | 531/546 | 200 |
| 910 ~ 1241 | 100% | 100% | 0 / 0 | — | 546/546 | 325 ~ 656 |

- **도달 범위는 fixed 방식의 합집합과 같다** (예상대로: 같은 (y,z,R) 의 5제약 해집합 = 모든 offset 의 6제약 해집합의 합집합). 입구 쪽 손실은 전부 "rail" (해 곡선이 레일 창 밖) 이고, 5제약 해가 없는 칸 (none) 과 벽 때문에 빠진 칸 (wall) 은 0.
- unfixed 만 되는 8 / 23 칸은 **허용 오차 경계 효과**다. 그 칸들의 해는 잔차 0.5 ~ 1.0 mm, 0.2 ~ 0.47° 로 허용 (1 mm / 0.5°) 바로 안쪽이고 J5 가 한계 −70° 에 붙어 있다 (cuRobo 는 더 엄격히 수렴시켜 버린다). 높이 520 의 2 칸은 정확한 해지만 팔이 접힌 자세 (J2 125°, J6 ±162°) 라 자기 충돌로 걸렸을 수 있다. 추가 도달 범위로 보지 않는다. fixed 만 되는 칸은 0.
- 문서 §8 그대로 (곡선 따라가기 없이 multi-start 40 회만) 면 X 560 에서 70.7%, 660 에서 85.0% 로, 창 경계 (s = 0 근처) 칸을 놓친다. 1차원 해 곡선을 따라가는 단계가 필요하다.
- **해 선택이 삽입을 좌우한다.** σ_min 만 최대화하면 해 곡선 끝 (접촉x ≈ +325) 이 뽑혀 X ≥ 785 에서 pre-place 가 129/546 만 됐다. −50 mm 여유를 우선하자 X ≥ 910 에서 546/546, 785 에서 531/546. 관절 점프 중앙값 9.8°, 최대 36.6°.
- 칸별 해 곡선 폭 (벽 안 격자점 수) 중앙값 15 × 25 mm. 0 인 칸 없음 → 안쪽 X 에서는 s 를 고를 여유가 수백 mm 있다.
- 시간 (같은 scipy, CPU 1 코어, 칸당): 5제약 multi-start 40 회 27 s + 곡선 따라가기 6 s (사전계산, 모든 X 에 재사용). 6제약 multi-start 40 회는 offset 하나에 3.5 s → 5제약은 시작점당 약 8 배 느리다 (nfev 중앙값 52, 반복 한도 5.6%). 곡선 따라가기 자체가 이어 풀기 (seed 있음) 라 격자점당 1 회면 되므로, "6제약 × 레일 격자 41 개 = 141 s" 는 cold start 기준 과대 추정이다. 전체 사전계산 988 s (32 코어), X 별 선택 약 20 s. cuRobo GPU (fixed sweep 전체 20 s) 와는 비교하지 않았다.
- 실험 A: 해석 Jacobian ↔ 유한차분 1e-10. 무작위 (s, q) 200 개 → 5제약 IK + s 역산으로 자세 복원 200/200. s 만 바꾸면 접촉면이 [Δs, 0, 0] 이동하는 것은 구성상 참.

## 안 본 것 / 주의
- 자기 충돌 (cuRobo 는 봄), 흡착컵·든 상자·쌓인 상자·레일 구조물 충돌, MuJoCo 검사 → 실험 D 의 충돌 부분은 **하지 않았다**.
- 벽 검사는 x 에 무관한 옆벽·바닥·장착면만이라, "보상된 s 에서 다시 평가할" 장애물이 아직 없다.
- pre-place 는 −40 mm 한 점만 이어 풀었다. 삽입 경로 연속성 (IK branch 유지) 은 점프 각으로만 봤다.
- 고른 s 는 25 mm 격자값이다 (연속 최적화 아님). 10 mm 세분화는 하지 않았다.
- `viewer.html` 은 스크립트 문법 검사 (node --check) 만 했고 브라우저에서 열어 보지는 않았다.
- 관절 한계는 bounds 라 "joint limit" 실패를 nonconvergence 와 구분하지 못한다.
- 치수는 모델값 (베이스 (0.21, 0.28, 0.672), 바닥판 620 mm 아래, 폭 480, 높이 568, 컵 160 mm). 실측과 다르면 결과도 달라진다.

## 파일
| 파일 | 내용 |
|---|---|
| `rail_ik.py` | 실험 본체 (A, B, C, D 기구학). `fixed_rail/common.py` 의 FK·치수·벽 검사를 그대로 쓴다 |
| `build_viewer.py` → `viewer.html` | X 슬라이더, 보기: 상태 / s / σ_min / pre-place / fixed 와 비교 / 해 곡선 폭. 점에 마우스를 올리면 s, q |
| `rail_ik.log` / `.csv` / `.npz` / `settings.json` | 표 / 칸별 (X, y, h, 상태, s, σ_min, pre-place, q) / 격자 전체 (ok_ik, ok_wall, sigma, q_grid, …) / solver 설정 |
