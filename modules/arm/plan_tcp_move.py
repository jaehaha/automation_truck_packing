"""Plan a straight TCP move in trailer coordinates, with the rail at 0 mm."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from plan_cartesian_test import JOINT_HI, JOINT_LO, ROOT, Planner

FLOOR_CLEARANCE_M = .020
TCP_SPEED_MM_S = 55.0
JOINT_SPEED_DEG_S = 18.0
STAGE = "레일 고정 · 흡착컵 끝 직선 이동"


def plan_tcp_move(joint_deg, target_mm):
    joints = np.asarray(joint_deg, dtype=float)
    target = np.asarray(target_mm, dtype=float) / 1000
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError("시작 관절각 6개가 필요합니다.")
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("유한한 트레일러 좌표 X, Y, Z가 필요합니다.")
    planner = Planner({"joint_deg": joints.tolist(), "initial_rail_mm": 0})
    state = planner.start.copy()
    if not planner.valid(state, FLOOR_CLEARANCE_M):
        raise ValueError("시작 자세가 참고 모델의 충돌 또는 바닥 여유 조건을 충족하지 않습니다.")
    start_xyz = planner.fk(state)[:3, 3]
    distance_mm = float(np.linalg.norm(target - start_xyz) * 1000)
    if distance_mm < .05:
        raise ValueError("이미 목표 위치에 있습니다.")

    # Quintic progress starts and ends at zero speed. Solve from the previous
    # joint posture to choose the nearby IK branch, leaving wrist roll fixed.
    fractions = np.linspace(0, 1, max(81, int(np.ceil(distance_mm / 1.5)) + 1))
    progress = fractions**3 * (10 - 15 * fractions + 6 * fractions**2)
    states = [state.copy()]
    poses = [start_xyz * 1000]
    for fraction in progress[1:]:
        xyz = start_xyz + fraction * (target - start_xyz)
        previous = state[1:6].copy()

        def residual(first_five):
            probe = np.r_[0.0, first_five, state[6]]
            position_error = planner.fk(probe)[:3, 3] - xyz
            return np.r_[20 * position_error, 1e-4 * (first_five - previous)]

        fit = least_squares(residual, np.clip(previous, JOINT_LO[:5] + 1e-9, JOINT_HI[:5] - 1e-9),
                            bounds=(JOINT_LO[:5], JOINT_HI[:5]), max_nfev=120,
                            ftol=1e-10, xtol=1e-10, gtol=1e-10)
        next_state = np.r_[0.0, fit.x, state[6]]
        pose = planner.fk(next_state)[:3, 3]
        if np.linalg.norm(pose - xyz) > .0001 or not planner.edge(state, next_state, FLOOR_CLEARANCE_M):
            raise ValueError(f"레일을 고정한 직선 경로가 {fraction:.0%} 지점에서 도달 또는 충돌 검사를 통과하지 못했습니다.")
        state = next_state
        states.append(state)
        poses.append(pose * 1000)

    angles_deg = np.degrees(np.asarray(states)[:, 1:])
    positions_mm = np.asarray(poses)
    joint_per_fraction = np.abs(np.diff(angles_deg, axis=0) / np.diff(fractions)[:, None]).max()
    duration = np.ceil(20 * max(1.875 * distance_mm / TCP_SPEED_MM_S,
                                joint_per_fraction / JOINT_SPEED_DEG_S, 1.0)) / 20
    times = fractions * duration
    differences = np.diff(times)
    return {
        "motion_type": "fixed_rail_tcp",
        "title": f"흡착컵 끝 ({', '.join(f'{v:g}' for v in target_mm)}) mm로 이동",
        "target_mm": list(target_mm),
        "initial_rail_mm": 0,
        "final_rail_mm": 0,
        "initial_joint_deg": joints.tolist(),
        "config_used": planner.c,
        "duration_s": float(duration),
        "segments": [{"name": STAGE, "start_s": 0, "end_s": float(duration)}],
        "points": [{"t": float(t), "rail_mm": 0, "q_deg": q.tolist(),
                    "tcp_mm": xyz.tolist(), "stage": STAGE}
                   for t, q, xyz in zip(times, angles_deg, positions_mm)],
        "speed_report": {"joint_deg_s": float((np.abs(np.diff(angles_deg, axis=0)) / differences[:, None]).max()),
                         "tcp_mm_s": float((np.linalg.norm(np.diff(positions_mm, axis=0), axis=1) / differences).max()),
                         "rail_mm_s": 0},
        "validation": {"reference_collision_checks": planner.checks, "floor_clearance_mm": 20,
                       "physical_collision_validation": False},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-mm", type=float, nargs=3, default=[500, 250, 100], metavar=("X", "Y", "Z"))
    parser.add_argument("--output", type=Path, default=ROOT / "pipeline/settings/manibox_tcp_500_250_100.json")
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--joints-deg", type=float, nargs=6)
    start.add_argument("--read-current-arm", action="store_true", help="Read CAN feedback without sending commands")
    parser.add_argument("--can", default="can0")
    args = parser.parse_args()
    joints = args.joints_deg
    if args.read_current_arm:
        from run_cartesian_test import MotionFault, PiperArm

        try:
            arm = PiperArm(args.can)
            try:
                joints = arm.ready()
            finally:
                arm.close()
        except MotionFault as error:
            parser.exit(1, f"CAN 시작 자세 확인 실패 · {error}\n")
    try:
        plan = plan_tcp_move(joints, args.target_mm)
    except ValueError as error:
        parser.exit(1, f"경로 계획 실패 · {error}\n")
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    print(json.dumps({"output": str(args.output), "start_tcp_mm": plan["points"][0]["tcp_mm"],
                      "end_tcp_mm": plan["points"][-1]["tcp_mm"], "duration_s": plan["duration_s"],
                      "speed_report": plan["speed_report"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
