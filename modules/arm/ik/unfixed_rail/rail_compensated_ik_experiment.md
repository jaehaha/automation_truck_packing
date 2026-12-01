# 5-Constraint IK with Analytical Rail Compensation

## 1. 에이전트 작업 지시

기존 Piper + linear rail MuJoCo 환경 및 로봇 모델을 조사하고, 아래 방법을 별도 실험 모듈로 구현하여 검증하라. 기존 제어 코드는 보존한다. 실제 URDF/MJCF, joint limits, TCP site, rail joint, mounting transform을 확인하고 임시 수치보다 모델의 확인된 값을 우선한다. 변경된 값과 근거를 기록한다. 실험은 시뮬레이션에서 수행하며 실제 장비를 자동 구동하지 않는다.

## 2. 시스템 및 좌표계

- 6-DoF AgileX Piper를 역방향으로 매달아 1-DoF linear rail에 부착한다.
- 그리퍼 대신 suction cup을 사용한다. TCP는 흡착 접촉면 중심으로 정의한다.
- 5종의 박스를 출구 쪽에서 윗면에 흡착하고 회전시켜 컨테이너 안쪽부터 아래에서 위로 적재한다. 적재 시 박스의 흡착된 면은 출구(-X)를 향한다.
- 박스 윗면 ArUco marker를 사용한다. 본 실험에서는 우선 목표 TCP pose를 직접 입력하고, 이후 marker pose 및 box-to-TCP 변환과 통합한다.

CF = MuJoCo world, right-handed, 단위 m/rad. 원점은 출구측 가까운 벽의 바닥 외곽 코너이다.

| 항목 | 임시 값 |
|---|---|
| +X | 출구에서 내부로, 레일 방향 |
| +Y | 가까운 벽에서 먼 벽으로 |
| +Z | 바닥에서 위로 |
| 컨테이너 X 범위 | 0–1.6 m |
| 컨테이너 Y 범위 | 0–0.56 m |
| 레일 변위 s | 0–1.0 m |
| s=0에서 arm base | (0.21, 0.28, 0.672) m |
| 적재 영역 X | 0.421–1.241 m |
| 적재 영역 Y | 0.04–0.52 m |
| 적재 바닥 Z | 0.052 m |
| 최대 적재 높이 | 미확정, 모델 및 박스 치수 확인 필요 |

위 수치는 calibration 이전의 임시 값이다. 장착 회전 R_B, TCP offset, rail zero, 박스 치수 및 흡착 하중 한계는 추정하지 말고 확인하거나 설정값으로 분리한다.

## 3. 핵심 가설

레일이 X 방향 병진만 수행하므로 Piper 단독 IK에서는 X 위치 제약을 제거하고 Y, Z 및 회전만 만족시키면 된다. 그 결과의 X 위치를 FK로 계산하고 레일 변위로 보상한다. 6개 관절 변수와 독립적인 5개 task constraint를 갖는 문제이므로 reduced Jacobian rank가 5인 곳에서는 국소적으로 1차원 해 자유도가 존재한다. 전체 7-DoF 시스템의 6개 pose constraint와 동등한 기하학적 문제이다.

이 방식이 전체 적재면을 반드시 커버하거나 수치적으로 항상 더 빠르다는 가정은 하지 않는다. 실험으로 확인한다.

## 4. Forward Kinematics

q = [q1,...,q6]^T, s ∈ [s_min,s_max].

p_B0 = [0.21, 0.28, 0.672]^T, e_x = [1,0,0]^T.

베이스 기준 TCP FK를 (f(q), R_F(q))라 하고, 역방향 장착 회전을 R_B라 한다. f와 R_F에는 suction TCP offset을 포함한다.

$$p_0(q)=p_{B0}+R_B f(q)$$
$$p(s,q)=p_0(q)+s e_x$$
$$R(s,q)=R_B R_F(q)=R(q)$$

MuJoCo FK를 직접 사용한다면 s=0에서 TCP world pose를 얻어 p_0(q), R(q)로 사용해도 된다. 이때 베이스 오프셋이나 TCP offset을 중복 적용하지 않는다.

## 5. Reduced IK 및 레일 위치 결정

목표 TCP pose: p_g=(x_g,y_g,z_g), R_g ∈ SO(3).

$$p_{0,y}(q)=y_g,\quad p_{0,z}(q)=z_g,\quad R(q)=R_g$$

회전 3개, 위치 2개로 총 5개 제약이다. X 위치는 자유변수로 둔다.

$$\boxed{s(q)=x_g-p_{0,x}(q)=x_g-0.21-[R_B f(q)]_x}$$

따라서 reduced IK 해 q에 대해 s(q)가 유효하면 다음이 성립한다.

$$p(s(q),q)=(x_g,y_g,z_g)^T$$

필수 조건:

$$q_{min}\le q\le q_{max},\qquad s_{min}\le s(q)\le s_{max}$$
$$d_{collision}(s(q),q)\ge d_{safe}$$

레일 범위를 벗어난 해를 단순 clamp하지 않는다. 다른 IK 해를 찾거나 실패로 분류한다. 레일 위치에 따라 달라지는 충돌 검사 및 목적함수는 반드시 보상된 s에서 평가한다.

### 5.1 자세 제약의 정의

박스 외향 흡착면 법선이 -e_x가 되도록 목표 box rotation을 설정한다. 실제 TCP의 어느 로컬 축이 흡착 방향인지는 모델에서 확인한다. 흡착 방향과 박스 외향 법선은 정의에 따라 반대일 수 있다. 박스의 면 내 회전도 적재 방향에 맞춰 고정하여 R_g를 구성한다. 단순히 법선만 고정하고 roll을 자유롭게 하면 회전 제약은 2개가 되므로 본 5-constraint 실험과 구분한다.

박스 목표 pose와 흡착 후 상대 변환을 알고 있다면:

$$T^W_{TCP,g}=T^W_{Box,g}(T^{TCP}_{Box})^{-1}$$

박스 중심 좌표를 TCP 좌표로 직접 사용하지 않는다.

## 6. 수치 IK 구현

World 기준 geometric Jacobian J ∈ R^(6×6), 행 순서 [vx,vy,vz,wx,wy,wz]를 가정한다. 라이브러리의 실제 행 순서를 확인한다.

$$J_r=\begin{bmatrix}J_y\\J_z\\J_{\omega_x}\\J_{\omega_y}\\J_{\omega_z}\end{bmatrix}\in\mathbb R^{5\times6}$$

$$e_r(q)=\begin{bmatrix}y_g-p_{0,y}(q)\\z_g-p_{0,z}(q)\\\operatorname{Log}(R_gR(q)^T)^\vee\end{bmatrix}$$

Jacobian과 rotation error는 같은 world frame으로 표현한다. 선속도와 각속도의 단위 차이는 characteristic length l 또는 가중 행렬 W로 정규화한다. 예: W=diag(1,1,l,l,l), A=W J_r, b=W e_r.

Damped least squares:

$$A^\#=A^T(AA^T+\lambda^2I_5)^{-1}$$
$$q_{k+1}=q_k+\eta A^\# b$$

선형계 풀이를 사용하고 explicit inverse는 피한다. step limit, joint bounds, line search 및 종료 조건을 설정한다. 큰 회전 오차에서는 SO(3) residual의 정확한 미분을 사용하는 constrained solver도 비교할 수 있다.

선택적으로 null-space 최적화를 적용한다.

$$\Delta q=A^\# b-k(I_6-A^\dagger A)\nabla_q C(q)$$

여기서 A†는 Moore–Penrose pseudoinverse이다. 이 투영은 1차 미분 수준에서 task를 유지하며 유한 step의 정확한 제약 만족을 보장하지 않으므로 재수렴을 확인한다. 관절 범위, 레일 범위, 충돌을 포함하는 SQP/SLSQP 등의 constrained optimization도 선택 가능하다.

## 7. 해 선택 및 목적함수

가능한 IK 해 집합 중 다음 비용을 최소화한다.

$$C(q)=-\alpha\hat w(q)+\beta\left(\frac{s(q)-s_c}{L}\right)^2+\gamma\|D(q-q_c)\|^2$$

- s_c, q_c: 현재 레일 및 관절 상태
- L: rail travel, D: 관절 범위 기반 정규화
- w: 스케일링된 Piper 6×6 Jacobian의 Yoshikawa manipulability 또는 최소 singular value
- α, β, γ: 설정 가능하며 실험 시 기록

$$w(q)=\sqrt{\det(J_sJ_s^T)}=\prod_i\sigma_i(J_s)$$

J_s는 단위 보정한 Jacobian이다. 수치적으로 SVD를 권장한다. 고정 레일 상태에서 삽입하려면 Piper 단독 Jacobian 품질을 평가해야 하며, reduced Jacobian 품질만으로 X 삽입 가능성을 판단하지 않는다. 선택적으로 joint-limit margin, clearance, 삽입 방향 조작성을 추가한다. 제약 위반은 비용이 낮아도 유효 해가 아니다.

## 8. 구현 절차 (pseudocode)

```python
def solve_rail_compensated_ik(target_pose, current_state, seeds):
    candidates = []
    for q_init in seeds:
        q = solve_reduced_ik(target_pose.yz, target_pose.R, q_init)
        if q is None or not joint_limits_ok(q):
            continue
        p0, R = fk_at_rail_zero(q)
        s = target_pose.x - p0[0]
        if not rail_limits_ok(s):
            continue
        if not collision_free(s, q):
            continue
        if not full_pose_error_ok(fk(s, q), target_pose):
            continue
        candidates.append((cost(s, q, current_state), s, q))
    return min(candidates, key=lambda c: c[0]) if candidates else None
```

초기 구현은 multi-start DLS + 필터링으로 수행한다. seed는 현재 관절 상태, home pose, 유효 관절 범위의 재현 가능한 랜덤 샘플 및 인접 grid 성공 해를 사용한다. 이후 rail bound 및 collision을 직접 반영하는 constrained solver 또는 null-space 최적화를 추가한다. 단순 multi-start는 모든 IK 해를 발견한다는 보장이 없다. 실패를 곧바로 물리적 도달 불가능으로 분류하지 않는다.

## 9. Reachability Map

고정 레일 s=0에서 목표 자세를 갖는 workspace:

$$W_R=\{p_0(q)\mid R(q)=R_g, q\in Q\}$$

단면:

$$W_R(x')=\{(y,z)\mid (x',y,z)\in W_R\}$$

충돌을 제외한 목표면 x=x_g의 도달 가능 영역:

$$\boxed{A(x_g)=\bigcup_{x'\in[x_g-s_{max},\,x_g-s_{min}]} W_R(x')}$$

실제 도달 가능 영역은 위 조건과 보상된 (s,q)의 충돌 제약을 모두 만족하는 점으로 제한한다. 레일 범위가 충분하면 전체 YZ 투영을 커버할 수 있지만, 유한 rail travel 때문에 목표 X마다 coverage가 달라질 수 있다.

사전 계산 가능한 lookup table: key=(y,z,R_g), value=복수의 (q,p0_x,manipulability). 목표 x가 입력되면 각 후보의 s=x_g-p0_x를 계산하고 rail limit, 현 환경 충돌, 비용으로 선택한다. 단일 최적 해만 저장하면 다른 x에서 가능한 해를 놓칠 수 있다. 근접 grid 해는 IK seed로 사용하고 최종 FK 검증을 거친다. 적재된 박스에 따른 충돌 여부는 실시간으로 재평가한다.

## 10. 실험 설계

### A. FK 및 Jacobian 검증

- 여러 q에서 s만 변경했을 때 TCP 변위가 [Δs,0,0], 회전 변화가 0인지 확인한다.
- geometric Jacobian을 finite difference로 검증한다.
- 임의의 유효 (s,q)에서 생성한 FK 목표로 역문제를 테스트한다. 원래 관절값 복원이 아니라 목표 pose 복원을 평가한다.

### B. YZ 면 및 전체 적재 공간 coverage

- 목표 X: 초기 예시 0.421, 0.831, 1.241 m 및 추가 내부 단면. 이는 TCP 공간 탐색용이며 실제 박스 목표 중심/면 좌표는 박스 크기로 산출한다.
- Y: 0.04–0.52 m, Z: 0.052부터 확인된 적재 상한까지. 상한 미확정이면 임시 탐색 범위를 명시한다.
- 초기 grid 0.02 m, 경계 및 실패 주변 0.01 m 이하로 세분화한다.
- 목표 회전은 먼저 1개로 고정하고 필요 시 박스의 면 내 방향별로 별도 평가한다.
- 충돌 없는 기구학적 실험과 빈 컨테이너 충돌 검사, 적재된 박스가 있는 경우를 분리한다.
- 각각 성공, rail limit, joint limit, collision, numerical nonconvergence 등을 기록한다. 복수 실패 원인이 있는 경우 후보별 이유를 기록한다.

### C. Baseline 비교

1. Baseline: rail grid search + full 6-constraint IK. rail grid 0.01 m를 초기 설정으로 사용하고 필요 시 세분화한다.
2. Proposed: reduced 5-constraint IK + analytical rail compensation.
3. Optional: rail 포함 7-DoF full-pose IK 또는 constrained optimization.

같은 target, collision model, pose tolerance, seed 정책 및 비용함수를 적용한다. 동일 시간 예산과 각 방식의 자연스러운 설정 두 조건에서 비교한다. baseline의 grid 간격은 결과에 영향을 주므로 명시한다. precomputation 시간과 online query 시간을 분리한다.

### D. 실제 적재 경로 검증

점별 도달 가능성이 연속 이동 가능성을 보장하지 않는다. 적재 시 레일을 먼저 이동하고 고정한다는 초기 운용 가정 아래, 하나의 s에서 pre-place → insertion → release → retreat 경로 전체에 대한 연속 IK 및 충돌 검사를 수행한다. 출구측에서 내부로 삽입할 때 이동 방향은 +X, 후퇴는 -X를 기본으로 하되 실제 박스/환경 모델에 따라 수정한다.

- 흡착 중 박스 형상을 TCP에 부착한 collision geometry로 포함한다.
- 기존 적재 박스, 벽, 바닥, 로봇, 레일 구조물과 충돌을 확인한다.
- 의도된 최종 접촉 및 suction 접촉만 별도 정책으로 허용한다. 다른 침투는 허용하지 않는다.
- 경로 전 구간에서 joint/velocity/acceleration limits, clearance, Jacobian 품질 및 IK branch 연속성을 검증한다.
- 레일 선이동 자체와 픽업 후 회전·이송 경로도 검증한다.
- 고정 레일 삽입이 불가능하다면 다른 s 후보를 시도하고, 필요 시 coordinated 7-DoF planning을 별도 비교한다.
- 실제 흡착력, 전단 하중 및 가속도 제한은 기구학 실험과 별도로 확인한다.

## 11. 평가 지표 및 산출물

초기 수치 성공 기준(실제 calibration 정확도가 아님): 위치 오차 ≤ 1 mm, 회전 geodesic error ≤ 0.5 deg, 관절/레일 한계 만족, 충돌 정책 만족. 허용 오차는 config로 분리한다.

- Coverage = 유효 해를 찾은 grid 점 수 / 전체 평가 grid 점 수. 실제 연속 면적의 근사치이며 numerical nonconvergence를 포함한 알고리즘 성공률이다.
- 최종 TCP 위치·회전 오차, query latency median/p95, precompute 시간, IK iteration 및 seed 수.
- 레일 이동량, 관절 이동량, Jacobian 최소 singular value 및 manipulability, 경로 성공률.
- 3D orientation-constrained workspace, X별 YZ coverage heatmap, 목표점별 rail position heatmap, manipulability heatmap, baseline 비교 그래프.
- target pose, s, q, FK residual, status, collision clearance, runtime을 CSV/JSON으로 저장한다. random seed 및 solver 설정도 저장한다.

## 12. 완료 조건

기존 프로젝트에 맞는 실행 명령, 구현 파일 위치, 설정값, 재현 가능한 테스트, 시각화 및 비교 결과를 제공한다. 기존 모델의 실제 좌표계와 본 문서의 임시 좌표계 차이, 실패 사례 및 미확인 파라미터를 명시한다. 실제로 실행하지 못한 항목은 성공으로 보고하지 않는다.

핵심 검증 질문: X 위치 제약을 제거한 IK로 YZ 및 자세를 만족한 뒤 rail compensation을 적용하는 방식이 기존 rail grid search와 비교하여 얼마나 넓은 영역을 얼마나 빠르고 안정적으로 커버하는가? 그리고 동일 레일 위치에서 실제 박스 삽입 경로까지 실현 가능한가?
