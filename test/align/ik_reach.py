"""align IK 도달 실험 — 팔·카메라 없이 돈다 (cuRobo, GPU 필요):

    ~/miniconda3/envs/capstone2/bin/python test/align/ik_reach.py

가르친 자세 (modules/camera/target_marker.json: Shift 관측 자세 q_deg, Ctrl+Shift 접촉 자세 contact_q_deg) 는
"가르칠 때의 마커 위치" 에 묶여 있다. 레일을 옮겨 마커가 PiPER 베이스에서 x 로 d 만큼 다른 곳에 있으면
align 이 가야 하는 플랜지 목표 (관측 → 호버 → 접촉) 도 베이스 x 로 d 만큼 옮겨진다 (방향은 그대로).
d = -400 ~ +400 mm 를 25 mm 간격으로 바꿔 가며 그 목표들의 IK 가 풀리는지 본다.

  * 레일 축 = 베이스 +x (camera_config.json 의 piper: rail_axis_cf = +x, base_rpy = (180, 0, 0) — 모델 값)
  * d > 0: 마커가 가르칠 때보다 베이스 +x 쪽 (= 레일을 그만큼 -쪽으로 옮긴 것)
  * IK 는 skills.solve_ik 와 같은 cuRobo 설정 (modules/arm/curobo/piper.yml, 자기 충돌만 검사)
  * 풀린 해는 piper_sdk FK 로 다시 계산해 목표와 비교한다 (cuRobo 와 독립된 검산)

두 번째 표 (도달 지도): 공구가 아래를 보는 자세를 x 위치 × 기울기로 훑어, 어디서 가르쳐야 x 여유가 생기는지 본다.

결과: 표를 출력하고 test/align/ik_reach.csv 로 저장. 독립 검산은 test/align/cross_check.py.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "arm"))
import skills                                    # noqa: E402  (torch 를 부르기 전에 TORCHDYNAMO_DISABLE 설정)
from arm import JOINT_HI, JOINT_LO               # noqa: E402

OFFSETS_MM = range(-400, 401, 25)
HEADLINE_MM = (-200, 200)
FK_TOL_MM, FK_TOL_DEG = 1.0, 0.5                 # 검산 허용 오차
RETRY_SEEDS = 512                                # 32 seed 로 안 풀리면 이만큼으로 한 번 더 (수치 실패와 구분)
LO, HI = np.degrees(JOINT_LO), np.degrees(JOINT_HI)   # 실물 이동 (_move_real) 이 받아 주는 한계

_BIG_IK = None


def ik_solutions(T, retry=True) -> np.ndarray:
    """플랜지 목표 4x4 → 한계 안이고 FK 검산을 통과한 관절 해 전부 (n, 6) deg. skills.solve_ik 와 같은 호출."""
    global _BIG_IK
    import torch
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.types import GoalToolPose, Pose

    if skills._IK is None:
        skills._IK = InverseKinematics(InverseKinematicsCfg.create(robot=str(skills.CUROBO_ROBOT_YML), num_seeds=32))
    goal = Pose(position=torch.tensor([T[:3, 3]], device="cuda", dtype=torch.float32),
                quaternion=torch.tensor([skills._rot_to_quat_wxyz(T[:3, :3])], device="cuda", dtype=torch.float32))

    def run(ik, seeds):
        result = ik.solve_pose(GoalToolPose.from_poses({ik.tool_frames[0]: goal}, num_goalset=1), return_seeds=seeds)
        ok = result.success.detach().cpu().numpy().reshape(-1)
        sols = np.degrees(result.js_solution.position.detach().cpu().numpy().reshape(len(ok), -1)[:, :6])[ok]
        return np.array([q for q in sols if np.all(q >= LO - 1e-3) and np.all(q <= HI + 1e-3)
                         and fk_error(q, T)[0] < FK_TOL_MM and fk_error(q, T)[1] < FK_TOL_DEG]).reshape(-1, 6)

    sols = run(skills._IK, 32)
    if not len(sols) and retry:
        if _BIG_IK is None:
            _BIG_IK = InverseKinematics(InverseKinematicsCfg.create(robot=str(skills.CUROBO_ROBOT_YML),
                                                                    num_seeds=RETRY_SEEDS))
        sols = run(_BIG_IK, RETRY_SEEDS)
    return sols


def fk_error(q_deg, T) -> tuple[float, float]:
    """piper_sdk FK(q) 와 목표 T 의 차이 → (위치 mm, 방향 deg)."""
    F = skills.flange_pose(q_deg)
    cos = (np.trace(F[:3, :3].T @ T[:3, :3]) - 1) / 2
    return float(np.linalg.norm(F[:3, 3] - T[:3, 3]) * 1000), float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def nearest(sols, q_ref) -> tuple[np.ndarray, float]:
    """skills.solve_ik 와 같은 기준 (관절별 차이의 최댓값) 으로 q_ref 에 가장 가까운 해와 그 차이 [deg]."""
    jump = np.abs(sols - np.asarray(q_ref, float)).max(axis=1)
    return sols[jump.argmin()], float(jump.min())


def shifted(T, d_mm) -> np.ndarray:
    out = T.copy()
    out[0, 3] += d_mm / 1000.0
    return out


def _down(tilt_deg) -> np.ndarray:
    """공구가 아래를 보는 플랜지 자세 Ry(기울기). 0° = 공구축이 정확히 수직 (베이스 +z = 아래),
    + 는 공구 끝이 +x 쪽으로 기운 것 (가르친 관측 자세 ≈ +9.5°, approach 경로 끝 ≈ -9°)."""
    t = np.radians(tilt_deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]
    return T


XS_MM = range(-650, 651, 25)


def _row(T, z_m) -> tuple[str, int, tuple[int, int] | None]:
    """T 의 방향으로 x 를 훑어 → ("#.." 한 줄, 풀리는 가장 긴 x 구간의 폭 mm, 그 구간)."""
    line, best, run = "", None, []
    for x in XS_MM:
        T[:3, 3] = [x / 1000.0, 0.0, z_m]
        ok = bool(len(ik_solutions(T)))
        line += "#" if ok else "."
        run = run + [x] if ok else []
        if run and (best is None or run[-1] - run[0] > best[1] - best[0]):
            best = (run[0], run[-1])
    return line, (-1 if best is None else best[1] - best[0]), best


def reach_map(z_m):
    """높이 z (베이스 아래, m) 한 곳의 x × 기울기 도달 지도."""
    print(f"\n도달 지도 — 플랜지 높이 z = {z_m * 1000:.0f} mm, y = 0  (# 풀림, . 안 풀림)")
    print("  기울기   x = -650 mm" + " " * 14 + "0" + " " * 21 + "+650    풀리는 가장 긴 x 구간")
    for tilt in range(40, -41, -5):
        line, width, best = _row(_down(tilt), z_m)
        span = "-" if best is None else f"{best[0]:+d} ~ {best[1]:+d} mm (폭 {width} mm)"
        print(f"  {tilt:+4d}°   {line}   {span}")


def span_table():
    """플랜지 높이 × 기울기 → 풀리는 가장 긴 x 구간의 폭 [mm]. 200 mm 를 옮겨도 풀리려면 폭 200 이상이 필요."""
    tilts = range(-40, 41, 10)
    print("\n풀리는 가장 긴 x 구간의 폭 [mm] (-: 한 점도 안 풀림) — 행: 플랜지 높이 z (베이스 아래), 열: 기울기")
    print("   z[mm] |" + "".join(f"{t:+6d}°" for t in tilts))
    for z_mm in range(250, 601, 25):
        cells = []
        for tilt in tilts:
            width = _row(_down(tilt), z_mm / 1000.0)[1]
            cells.append("     - " if width < 0 else f"{width:6d} ")
        print(f"   {z_mm:5d} |" + "".join(cells))


def main():
    saved = json.loads(skills.TARGET_MARKER.read_text(encoding="utf-8"))
    q_view, q_contact = np.array(saved["q_deg"], float), np.array(saved["contact_q_deg"], float)
    q_path_end = skills.APPROACH_TO_BUFFER_PATH_DEG[-1]
    G_view, G_contact_taught = skills.flange_pose(q_view), skills.flange_pose(q_contact)
    G_hover, G_contact = skills.contact_flange_goals(G_view, G_view, G_contact_taught)

    np.set_printoptions(precision=1, suppress=True, linewidth=160)
    print(f"가르친 관측 자세  {q_view}  플랜지 xyz {np.round(G_view[:3, 3] * 1000)} mm")
    print(f"가르친 접촉 자세  {q_contact}  플랜지 xyz {np.round(G_contact[:3, 3] * 1000)} mm")
    print(f"approach 경로 끝  {q_path_end}  플랜지 xyz {np.round(skills.flange_pose(q_path_end)[:3, 3] * 1000)} mm")
    print(f"한계 여유 (관측 자세): 아래 {np.round(q_view - LO, 1)}  위 {np.round(HI - q_view, 1)}\n")

    rows = []
    print("   d[mm] | 관측 IK  경로끝에서  가르친자세에서 | 호버 IK  접촉 IK | align 전체")
    for d in OFFSETS_MM:
        row = {"d_mm": d}
        view = ik_solutions(shifted(G_view, d))
        row["view_n"] = len(view)
        if len(view):
            q_v, row["view_from_taught_deg"] = nearest(view, q_view)
            row["view_from_path_end_deg"] = nearest(view, q_path_end)[1]
            row["view_q"] = np.round(q_v, 1).tolist()
            # align_real 과 같은 기준: 관측 자세 해 + (가르칠 때 관측 → 접촉 관절 차이)
            q_ref = q_v + q_contact - q_view
            for name, G in (("hover", G_hover), ("contact", G_contact)):
                sols = ik_solutions(shifted(G, d))
                row[f"{name}_n"] = len(sols)
                if len(sols):
                    q, jump = nearest(sols, q_ref)
                    row[f"{name}_jump_deg"], row[f"{name}_q"] = jump, np.round(q, 1).tolist()
        ok_ik = bool(row["view_n"] and row.get("hover_n") and row.get("contact_n"))
        # skills.solve_ik 는 기준 자세에서 IK_MAX_JUMP_DEG 넘게 벗어난 해를 거부한다
        ok_jump = ok_ik and max(row["hover_jump_deg"], row["contact_jump_deg"]) <= skills.IK_MAX_JUMP_DEG
        row["ik_all"] = ok_ik
        row["align_ok"] = ok_jump
        rows.append(row)

        def cell(n, deg=None):
            return "  -- " if not n else f"{n:3d}해" + ("" if deg is None else f" {deg:5.1f}°")
        mark = " ◀" if d in HEADLINE_MM else ""
        print(f"  {d:+5d}  | {cell(row['view_n'])}   {row.get('view_from_path_end_deg', float('nan')):6.1f}°   "
              f"{row.get('view_from_taught_deg', float('nan')):6.1f}°      | "
              f"{cell(row.get('hover_n'), row.get('hover_jump_deg'))}  "
              f"{cell(row.get('contact_n'), row.get('contact_jump_deg'))} | "
              f"{'OK' if ok_jump else ('IK 는 풀리나 60° 초과' if ok_ik else '불가')}{mark}")

    fields = ["d_mm", "view_n", "view_from_path_end_deg", "view_from_taught_deg", "hover_n", "hover_jump_deg",
              "contact_n", "contact_jump_deg", "ik_all", "align_ok", "view_q", "hover_q", "contact_q"]
    out = Path(__file__).with_name("ik_reach.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in row.items()})

    good = [r["d_mm"] for r in rows if r["align_ok"]]
    print(f"\n관측·호버·접촉 IK 가 모두 풀리는 d: {good[0]:+d} ~ {good[-1]:+d} mm ({len(good)}/{len(rows)} 점)"
          if good else "\n풀리는 d 없음")
    print(f"저장: {out.relative_to(ROOT)}")
    print("\n[IK 와 별개] 실물 align 의 관측 단계는 IK 가 아니라 servo_to_marker 이고, 시작 자세에서 "
          f"{skills.ALIGN_MAX_TOTAL_DEG:g}° 넘게 벗어나면 중단한다.")
    for d in HEADLINE_MM:
        r = next(r for r in rows if r["d_mm"] == d)
        if r["view_n"]:
            print(f"  d={d:+d}: approach 경로 끝 → 관측 목표까지 관절 최대 {r['view_from_path_end_deg']:.0f}° "
                  f"({'한도 안' if r['view_from_path_end_deg'] <= skills.ALIGN_MAX_TOTAL_DEG else '한도 초과 — 중단됨'})")


if __name__ == "__main__":
    main()
    reach_map(round(float(skills.flange_pose(json.loads(skills.TARGET_MARKER.read_text(encoding="utf-8"))
                                             ["contact_q_deg"])[2, 3]), 3))
    span_table()
