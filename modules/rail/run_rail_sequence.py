"""Move the rail through 500, 250 and 100 mm from physical zero."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arm"))
from run_cartesian_test import MotionFault, SerialRail  # noqa: E402

TARGETS_MM = (500, 250, 100)
DEFAULT_SPEED_MM_S = 300.0
DEFAULT_ACCEL_MM_S2 = 200.0
# Match the documented rail test envelope and respect the firmware's pulse caps.
MAX_SPEED_MM_S = 400.0
MAX_ACCEL_MM_S2 = 1500.0
MAX_STEPS_S = 5400.0
MAX_STEPS_S2 = 20100.0


def motion_profile(speed, accel, steps_per_mm):
    if not all(math.isfinite(value) and value > 0 for value in (speed, accel, steps_per_mm)):
        raise ValueError("속도, 가속도, steps/mm는 유한한 양수여야 합니다.")
    if speed > MAX_SPEED_MM_S or accel > MAX_ACCEL_MM_S2:
        raise ValueError("속도는 400 mm/s, 가속도는 1500 mm/s² 이하여야 합니다.")
    # Round down so a calibrated value at the pulse limit is accepted as float32.
    return {
        "speed_mm_s": min(speed, math.floor(MAX_STEPS_S / steps_per_mm * 1000 - 1e-6) / 1000),
        "accel_mm_s2": min(accel, math.floor(MAX_STEPS_S2 / steps_per_mm * 1000 - 1e-6) / 1000),
    }


def travel_seconds(distance, profile):
    speed, accel = profile["speed_mm_s"], profile["accel_mm_s2"]
    if distance <= speed * speed / accel:
        return 2 * math.sqrt(distance / accel)
    return distance / speed + speed / accel


def run_sequence(rail, profile, tolerance_mm):
    previous = 0.0
    for target in TARGETS_MM:
        started = time.monotonic()
        rail.move(target)
        timeout = 2 * travel_seconds(abs(target - previous), profile) + 1
        if rail.wait_until_idle(timeout) != "DONE":
            raise MotionFault(f"레일이 {target} mm 이동을 완료하지 못했습니다.")
        rail.exchange("POS", "STEPS:")
        position = rail.read()["position"]
        if abs(position - target) > tolerance_mm:
            raise MotionFault(f"레일 위치 불일치. 목표 {target} mm, 응답 {position:.3f} mm")
        print(f"{target} mm 도착 · 펄스 기준 {position:.3f} mm · {time.monotonic() - started:.2f}초", flush=True)
        previous = position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED_MM_S, help="최고 속도 mm/s")
    parser.add_argument("--accel", type=float, default=DEFAULT_ACCEL_MM_S2, help="가속도 mm/s²")
    parser.add_argument("--execute", action="store_true", help="레일을 실제로 움직입니다.")
    parser.add_argument("--initialize-zero", action="store_true", help="레일이 실제 0 mm에 있을 때만 지정")
    args = parser.parse_args()
    profile = motion_profile(args.speed, args.accel, 2000 / 150)
    if not args.execute:
        nominal = sum(travel_seconds(abs(b - a), profile) for a, b in zip((0, *TARGETS_MM), TARGETS_MM))
        print(f"0 → 500 → 250 → 100 mm · 기본 보정 기준 {profile['speed_mm_s']:g} mm/s, "
              f"{profile['accel_mm_s2']:g} mm/s² · 순수 이동 예상 {nominal:.2f}초")
        return

    rail = SerialRail(args.port)
    try:
        if rail.state["moving"] or rail.state.get("random"):
            raise MotionFault("레일이 이미 움직이고 있습니다.")
        steps_per_mm = rail.state.get("steps_per_mm")
        if steps_per_mm is None:
            raise MotionFault("레일 STATUS에서 steps/mm를 읽지 못했습니다.")
        profile = motion_profile(args.speed, args.accel, steps_per_mm)
        if not rail.state["initialized"]:
            if not args.initialize_zero:
                raise MotionFault("실제 0 mm를 확인한 뒤 --initialize-zero를 지정하세요.")
            rail.initialize_zero()
        if abs(rail.read()["position"]) > .15:
            raise MotionFault("레일 시작 위치가 0 mm가 아닙니다.")
        print(f"0 → 500 → 250 → 100 mm · {profile['speed_mm_s']:g} mm/s · "
              f"{profile['accel_mm_s2']:g} mm/s²", flush=True)
        rail.configure(profile)
        try:
            run_sequence(rail, profile, max(.15, .5 / steps_per_mm + .001))
        except (KeyboardInterrupt, Exception):
            try:
                rail.stop()
                rail.wait_until_idle(3)
            except Exception as error:
                print(f"레일 정지 응답을 확인하지 못했습니다. {error}", file=sys.stderr)
            raise
    finally:
        try:
            rail.restore()
        finally:
            rail.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (MotionFault, OSError, ValueError) as error:
        print(f"중단 · {error}", file=sys.stderr)
        raise SystemExit(1)
