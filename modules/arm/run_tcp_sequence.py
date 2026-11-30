"""Enter trailer-frame TCP targets one after another, with units in cm by default."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import fcntl
import json
import math
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np

from arm import MOTION_LOCK, MotionFault, PiperArm
from plan_tcp_sequence import PlanningError, RAIL_ACCEL, RAIL_CAP, SequencePlanner
from run_cartesian_test import SerialRail, execute_guarded

ROOT = Path(__file__).resolve().parents[2]
DIRECTIONS = {"수평": "horizontal", "수직": "vertical", "horizontal": "horizontal", "vertical": "vertical"}


def parse_target(words, units):
    if len(words) != 4:
        raise ValueError("X Y Z 수직 또는 X Y Z 수평 형식으로 입력하세요.")
    direction = DIRECTIONS.get(words[3].lower())
    if direction is None:
        raise ValueError("컵 방향은 수직 또는 수평으로 입력하세요.")
    try:
        values = [float(value) for value in words[:3]]
    except ValueError as error:
        raise ValueError("X, Y, Z에 숫자를 입력하세요.") from error
    if not all(math.isfinite(value) for value in values):
        raise ValueError("X, Y, Z에 유한한 값을 입력하세요.")
    factor = 10 if units == "cm" else 1
    return [value * factor for value in values], direction


def snapshot_state(path):
    data = json.loads(path.read_text())
    angles = data.get("joint_deg", data.get("initial_joint_deg"))
    if angles is None or "initial_rail_mm" not in data:
        raise ValueError("시작 파일에 관절각 6개와 initial_rail_mm가 필요합니다.")
    return float(data["initial_rail_mm"]), np.asarray(angles, dtype=float)


def connect(args, stack):
    lockfile = stack.enter_context(MOTION_LOCK.open("w"))
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    arm = PiperArm(args.can)
    stack.callback(arm.close)
    arm.ready()
    rail = SerialRail(args.port)
    stack.callback(rail.close)
    stack.callback(rail.restore)
    rail.select_serial_mode()
    if not rail.state["initialized"]:
        if args.rail_mm is None:
            raise MotionFault("레일 좌표가 초기화되지 않았습니다. 실측 위치를 --rail-mm로 지정하세요.")
        rail.initialize_measured(args.rail_mm)
    rail.start_feedback()
    sleep(.08)
    position = rail.read()["position"]
    if args.rail_mm is not None and abs(position - args.rail_mm) > .5:
        raise MotionFault(f"레일 피드백 {position:.3f} mm와 입력한 위치가 일치하지 않습니다.")
    return arm, rail


def run(args):
    queued = deque(parse_target(words, args.units) for words in (args.target or []))
    interactive = not args.target
    planner = SequencePlanner()
    times = []
    with ExitStack() as stack:
        arm = rail = None
        if args.execute:
            arm, rail = connect(args, stack)
        else:
            rail_mm, joints = snapshot_state(args.snapshot)
        mode = "실물 실행" if args.execute else "오프라인 계획"
        print(f"{mode} · 단위 {args.units} · 수직 = −Z · 수평 = +X", flush=True)
        print(f"레일 기본 상한 {RAIL_CAP:g} mm/s · 가속도 {RAIL_ACCEL:g} mm/s²", flush=True)
        while True:
            if interactive:
                try:
                    line = input(f"X Y Z 방향 ({args.units}, 종료 q)> ").strip()
                except EOFError:
                    break
                if line.lower() in ("q", "quit", "종료"):
                    break
                if not line:
                    continue
            elif not queued:
                break
            try:
                target, direction = (parse_target(line.replace(",", " ").split(), args.units)
                                     if interactive else queued.popleft())
                if args.execute:
                    # Start each leg from actual state, not the previous plan.
                    joints = arm.ready()
                    rail_state = rail.read()
                    if rail_state["moving"]:
                        raise MotionFault("다음 목표 전 레일이 아직 정지하지 않았습니다.")
                    rail_mm = rail_state["position"]
                began = perf_counter()
                try:
                    plan = planner.plan(rail_mm, joints, target, direction, next_goal=queued[0] if queued else None)
                finally:
                    times.append(perf_counter() - began)
            except ValueError as error:
                print(f"목표 건너뜀 · {error}", file=sys.stderr)
                if not interactive:
                    return 1
                continue
            if plan is None:
                print("이미 목표 위치와 방향입니다.", flush=True)
                continue
            print(f"목표 {target} mm · 계산 {plan['planning_s']:.3f}초 · 계획 이동 {plan['duration_s']:.2f}초 · "
                  f"레일 {plan['initial_rail_mm']:.1f} → {plan['final_rail_mm']:.1f} mm", flush=True)
            for segment in plan["segments"]:
                if profile := segment.get("rail_profile"):
                    print(f"레일 구간 · 최고 {profile['speed_mm_s']:.1f} mm/s · "
                          f"가속도 {profile['accel_mm_s2']:g} mm/s²", flush=True)
            if args.execute:
                def guard(q, position, stage):
                    clearance = plan["segments"][stage]["floor_clearance_m"]
                    return planner.model.valid(np.r_[position / 1000, np.radians(q)], clearance)

                elapsed = execute_guarded(plan, arm, rail, guard=guard)
                joints = arm.read()
                rail_mm = rail.read()["position"]
                pose = planner.model.fk(np.r_[rail_mm / 1000, np.radians(joints)])
                print(f"도착 · FK {np.round(pose[:3, 3] * 1000, 1).tolist()} mm · 실측 피드백 기준 {elapsed:.2f}초", flush=True)
            else:
                last = plan["points"][-1]
                rail_mm, joints = last["rail_mm"], last["q_deg"]
        if times:
            print(f"계산 {len(times)}건 · 중앙값 {np.median(times):.3f}초 · 최댓값 {max(times):.3f}초")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", choices=("cm", "mm"), default="cm")
    parser.add_argument("--target", action="append", nargs=4, metavar=("X", "Y", "Z", "방향"))
    parser.add_argument("--snapshot", type=Path, default=ROOT / "pipeline/settings/manibox_tcp_600_300_0.json",
                        help="오프라인 시작 자세 파일")
    parser.add_argument("--execute", action="store_true", help="실물 팔과 레일을 제어합니다.")
    parser.add_argument("--rail-mm", type=float, help="초기에 실측한 레일 위치 mm")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--can", default="can0")
    args = parser.parse_args()
    if args.rail_mm is not None and (not args.execute or not 0 <= args.rail_mm <= 1000):
        parser.error("--rail-mm는 실물 실행 시 실측한 0~1000 mm 위치에만 사용하세요.")
    try:
        return run(args)
    except (PlanningError, MotionFault, OSError, ValueError) as error:
        print(f"중단 · {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
