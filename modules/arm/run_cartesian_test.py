"""Run the reviewed ManiBox path in ~30 s. Default: offline preparation only.

No automatic motor enabling, error reset, homing, or suction commands. The arm
must already hold its starting pose in CAN/MOVE_J mode. --execute is the only
mode that sends motion commands. --preflight only receives CAN and queries rail.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import struct
import stat
import sys
import threading
import termios
import time
from zoneinfo import ZoneInfo

import numpy as np

from cartesian_test_motion import Motion, rail_time, retime_plan, reverse_plan
from plan_cartesian_test import JOINT_HI, JOINT_LO, Planner
from plan_tcp_move import FLOOR_CLEARANCE_M, JOINT_SPEED_DEG_S, TCP_SPEED_MM_S
from manibox_fk import forward_kinematics, load_config

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "pipeline/settings"


class MotionFault(RuntimeError):
    pass


def serial_owners(port, proc_root=Path("/proc")):
    """Find non-cooperating openers too: pyserial exclusive uses advisory flock."""
    device = Path(port).stat()
    if not stat.S_ISCHR(device.st_mode):
        raise MotionFault(f"시리얼 포트가 문자 장치가 아닙니다: {port}")
    owners = []
    for process in Path(proc_root).iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            descriptors = list((process / "fd").iterdir())
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
        for descriptor in descriptors:
            try:
                target = descriptor.stat()
                if not stat.S_ISCHR(target.st_mode) or target.st_rdev != device.st_rdev:
                    continue
                args = (process / "cmdline").read_bytes().split(b"\0")
                name = Path(args[0].decode(errors="replace")).name
                if name.startswith("python") and len(args) > 1 and args[1] and not args[1].startswith(b"-"):
                    name = Path(args[1].decode(errors="replace")).name
                owners.append(f"{name} (PID {process.name})")
                break
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                continue
    return owners


def require_serial_available(port):
    owners = serial_owners(port)
    if owners:
        raise MotionFault(f"시리얼 포트 {port} 사용 중: {', '.join(owners)}. "
                          "GUI의 '연결 끊기' 또는 다른 프로그램의 포트 연결을 종료한 뒤 다시 실행하세요.")


def joint_frames(q_deg):
    q = np.asarray(q_deg, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise MotionFault("Invalid joint command")
    if np.any(np.radians(q) < JOINT_LO - 1e-6) or np.any(np.radians(q) > JOINT_HI + 1e-6):
        raise MotionFault("Joint command outside reference model limits")
    units = np.rint(q * 1000).astype(int)
    return [(0x155 + i, struct.pack(">ii", int(units[2*i]), int(units[2*i+1]))) for i in range(3)]


class PiperArm:
    """V2 wire format verified against installed piper_sdk 0.6.2.

    One SocketCAN socket receives feedback and sends commands. Received local
    commands from another socket are treated as conflicting control ownership.
    """
    def __init__(self, channel, speed_percent=20):
        import can
        self.can = can
        self.bus = can.Bus(interface="socketcan", channel=channel, receive_own_messages=False)
        self.frames = {}
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.error = None
        self.foreign = False
        self.last_q = None
        self.speed_percent = speed_percent
        self.last_mode = -math.inf
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        try:
            while not self.done.is_set():
                msg = self.bus.recv(.03)
                if msg is not None:
                    with self.lock:
                        if msg.arbitration_id in (0x151, 0x155, 0x156, 0x157):
                            self.foreign = True
                        age = max(0.0, time.time() - msg.timestamp) if msg.timestamp > 0 else 0.0
                        self.frames[msg.arbitration_id] = (time.monotonic() - age, bytes(msg.data))
        except Exception as error:
            self.error = error

    def read(self):
        if self.error:
            raise MotionFault(f"CAN receive failed: {self.error}")
        with self.lock:
            frames, foreign = dict(self.frames), self.foreign
        if foreign:
            raise MotionFault("Another CAN controller is sending joint/mode commands")
        now = time.monotonic()
        for ident in (0x2A1, 0x2A5, 0x2A6, 0x2A7):
            if ident not in frames or now - frames[ident][0] > .25 or len(frames[ident][1]) != 8:
                raise MotionFault(f"Missing/stale CAN frame {ident:#x}")
        joint_times = [frames[ident][0] for ident in (0x2A5, 0x2A6, 0x2A7)]
        if max(joint_times) - min(joint_times) > .05:
            raise MotionFault("Joint-pair feedback timestamps are not synchronized")
        status = frames[0x2A1][1]
        if status[0] != 1 or status[1] != 0 or status[2] != 1 or int.from_bytes(status[6:8], "big") != 0:
            raise MotionFault(f"Arm must already be CAN/MOVE_J, fault-free: {status.hex()}")
        for ident in range(0x261, 0x267):
            if ident not in frames or now - frames[ident][0] > .7 or len(frames[ident][1]) != 8:
                raise MotionFault(f"Missing/stale motor status {ident:#x}")
            if frames[ident][1][5] != 0x40:  # Enabled; no other FOC fault bits.
                raise MotionFault(f"Motor not enabled or faulted: {ident:#x}, {frames[ident][1].hex()}")
        q = np.array([value / 1000 for ident in (0x2A5, 0x2A6, 0x2A7)
                      for value in struct.unpack(">ii", frames[ident][1])])
        self.last_q = q.copy()
        return q

    def ready(self, timeout=2):
        until = time.monotonic() + timeout
        while True:
            try:
                q = self.read()
                time.sleep(.2)
                if np.max(np.abs(self.read() - q)) > .1:
                    raise MotionFault("Arm is not stationary")
                return q
            except MotionFault:
                if time.monotonic() >= until:
                    raise
                time.sleep(.03)

    def command(self, q):
        for ident, payload in joint_frames(q):
            self.bus.send(self.can.Message(arbitration_id=ident, data=payload, is_extended_id=False), timeout=.03)
        if time.monotonic() - self.last_mode > .1:
            # Same values/packing as MotionCtrl_2(0x01, MOVE_J, pct, 0x00).
            payload = bytes([1, 1, self.speed_percent, 0, 0, 0, 0, 0])
            self.bus.send(self.can.Message(arbitration_id=0x151, data=payload, is_extended_id=False), timeout=.03)
            self.last_mode = time.monotonic()

    def hold(self):
        # Never override teaching/emergency/fault mode or command stale angles.
        q = self.read()
        for ident, payload in joint_frames(q):
            self.bus.send(self.can.Message(arbitration_id=ident, data=payload, is_extended_id=False), timeout=.03)

    def close(self):
        self.done.set()
        self.thread.join(.15)
        self.bus.shutdown()


class SerialRail:
    def __init__(self, port):
        require_serial_available(port)  # Before opening: avoid a second reader/reset.
        import serial
        self.ser = serial.Serial(port=None, baudrate=115200, timeout=0, write_timeout=.2, exclusive=True)
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.port = port
        self.ser.open()
        self.kernel_exclusive = False
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.thread = None
        self.error = None
        self.buffer = bytearray()
        self.state = {"position": None, "position_time": 0.0, "initialized": False, "moving": False}
        try:
            # TIOCEXCL also excludes applications that do not use flock.
            fcntl.ioctl(self.ser.fileno(), termios.TIOCEXCL)
            self.kernel_exclusive = True
            require_serial_available(port)  # Catch openers racing with open().
            time.sleep(2)  # Opening some Arduino ports resets the controller.
            self._consume()
            self.exchange("STATUS", "STEPS:", 1)
        except BaseException:
            self._close_port()
            raise
        self.original = {key: self.state.get(key) for key in ("speed", "accel")}
        self.changed = False

    def _consume(self):
        self.buffer.extend(self.ser.read(self.ser.in_waiting))
        lines = []
        while b"\n" in self.buffer:
            raw, _, rest = self.buffer.partition(b"\n")
            self.buffer = bytearray(rest)
            line = raw.decode("ascii", errors="replace").strip()
            lines.append(line)
            if line.startswith("ERROR"):
                raise MotionFault(f"Rail: {line}")
            if line in ("INITIALIZED",):
                self.state["initialized"] = True
            if line in ("DONE", "STOPPED", "ALREADY STOPPED"):
                self.state["moving"] = False
                self.state["motion_result"] = line
            if line.startswith("MOVING TO:"):
                self.state["moving"] = True
                self.state["motion_result"] = None
            if line.startswith("POSITION:"):
                match = re.match(r"POSITION:\s*([-+0-9.]+)\s+mm", line)
                self.state["position"] = float(match[1]) if match else None
                self.state["position_time"] = time.monotonic()
            if line.startswith("MODE:"):
                self.state["mode"] = line.split(":", 1)[1].strip()
            for prefix, key in (("INITIALIZED:", "initialized"), ("MOVING:", "moving"), ("RANDOM TEST:", "random")):
                if line.startswith(prefix):
                    self.state[key] = line.split(":", 1)[1].strip() in ("YES", "ON")
            for prefix, key in (("SPEED mm/s:", "speed"), ("ACCEL mm/s^2:", "accel"),
                                ("STEPS/MM:", "steps_per_mm")):
                if line.startswith(prefix):
                    self.state[key] = float(line.split(":", 1)[1])
        return lines

    def exchange(self, command, expected, timeout=.5):
        with self.lock:
            self._consume()
            self.ser.write((command + "\n").encode("ascii"))
            self.ser.flush()
            until = time.monotonic() + timeout
            received = []
            while time.monotonic() < until:
                lines = self._consume()
                received.extend(lines)
                if any(line.startswith(expected) for line in lines):
                    return
                time.sleep(.003)
        detail = " | ".join(received[-8:]) or "수신 없음"
        if self.buffer:
            detail += f" / 미완성 수신: {bytes(self.buffer[-160:])!r}"
        raise MotionFault(f"No rail acknowledgement for {command} ({detail})")

    def select_serial_mode(self):
        if self.state["moving"] or self.state.get("random"):
            raise MotionFault("레일이 이미 움직이고 있습니다.")
        # Older firmware has no MODE field and already accepts serial motion.
        if self.state.get("mode") == "MANUAL":
            self.exchange("MODE SERIAL", "MODE: SERIAL")
            self.exchange("STATUS", "STEPS:")
            if self.state.get("mode") != "SERIAL" or self.state["moving"] or self.state.get("random"):
                raise MotionFault("레일의 시리얼 모드 및 정지 상태를 확인할 수 없습니다.")

    def initialize_zero(self):
        if self.state["moving"] or self.state.get("random"):
            raise MotionFault("Cannot initialize moving rail")
        self.exchange("INITIALIZE", "STEPS:")
        self.exchange("STATUS", "STEPS:")

    def initialize_measured(self, position):
        if self.state["initialized"] or self.state["moving"] or self.state.get("random"):
            raise MotionFault("Only a stationary, uninitialized rail can accept its measured position")
        self.exchange(f"MEASURE {position:.3f}", "STEPS:")
        self.exchange("STATUS", "STEPS:")

    def start_feedback(self):
        def worker():
            next_query = 0.0
            try:
                while not self.done.is_set():
                    with self.lock:
                        if time.monotonic() >= next_query:
                            self.ser.write(b"POS\n")
                            next_query = time.monotonic() + .02
                        self._consume()
                    self.done.wait(.003)
            except Exception as error:
                self.error = error
        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()

    def read(self):
        if self.error:
            raise MotionFault(f"Rail feedback failed: {self.error}")
        with self.lock:
            state = dict(self.state)
        if not state["initialized"] or state["position"] is None:
            raise MotionFault("Rail is not initialized; POSITION is unknown")
        if time.monotonic() - state["position_time"] > .25:
            raise MotionFault("Rail position feedback is stale")
        return state

    def configure(self, profile):
        self.changed = True
        self.exchange(f"SPEED {profile['speed_mm_s']:.6f}", "SPEED SET:")
        self.exchange(f"ACCEL {profile['accel_mm_s2']:.6f}", "ACCEL SET:")

    def move(self, position):
        self.exchange(f"MOVE {position:.3f}", "MOVING TO:")

    def wait_until_idle(self, timeout):
        """Consume completion frames when running without the feedback thread."""
        with self.lock:
            until = time.monotonic() + timeout
            while True:
                self._consume()
                if not self.state["moving"]:
                    return self.state.get("motion_result")
                if time.monotonic() >= until:
                    raise MotionFault("Rail did not finish before the deadline")
                time.sleep(.003)

    def stop(self):
        self.exchange("STOP", ("STOPPING", "STOPPED", "ALREADY STOPPED"), .6)

    def restore(self):
        if self.changed and not self.state["moving"]:
            for key, command, expected in (("speed", "SPEED", "SPEED SET:"), ("accel", "ACCEL", "ACCEL SET:")):
                if self.original[key] is not None:
                    self.exchange(f"{command} {self.original[key]}", expected)

    def close(self):
        self.done.set()
        if self.thread:
            self.thread.join(.2)
        self._close_port()

    def _close_port(self):
        try:
            if self.kernel_exclusive:
                fcntl.ioctl(self.ser.fileno(), termios.TIOCNXCL)
                self.kernel_exclusive = False
        finally:
            self.ser.close()


def validate_start(motion, q, rail_state):
    r0, q0 = motion.sample(0)
    if np.max(np.abs(q - q0)) > .5:
        raise MotionFault(f"Actual start differs from preview (>0.5°): {np.round(q-q0, 3)}")
    if rail_state["moving"] or abs(rail_state["position"] - r0) > .5:
        raise MotionFault(f"Rail must be stationary at the reviewed start, {r0:g} mm")


def execute_motion(plan, arm, rail, clock=time, guard=None, record=None, hover_only=False):
    """Use timed arm stages and a rail-feedback-driven middle stage."""
    motion = Motion(plan)
    fixed_rail_plan = plan.get("motion_type") == "fixed_rail_tcp"
    sequence_leg = plan.get("motion_type") == "tcp_sequence_leg"
    validate_start(motion, arm.read(), rail.read())
    began = clock.monotonic()
    last_goal = None
    last_send_time = None

    def step(goal, stage, source_t, fixed_rail=None):
        nonlocal last_goal, last_send_time
        q = arm.read()
        r = rail.read()
        if fixed_rail is not None and (abs(r["position"] - fixed_rail) > .5 or r["moving"]):
            raise MotionFault("Rail moved unexpectedly during an arm-only stage")
        if np.max(np.abs(np.asarray(goal) - q)) > 3:
            raise MotionFault("Arm tracking error exceeds 3°; stopping both devices")
        now = clock.monotonic()
        if last_goal is not None:
            allowed_step = 20 * max(now - last_send_time, .005) + .05
            if np.max(np.abs(np.asarray(goal) - last_goal)) > allowed_step:
                raise MotionFault("Joint command jumped beyond the 20°/s envelope")
        if guard and not guard(q, r["position"], stage):
            raise MotionFault("Measured-state FK violates the reference collision/clearance model")
        arm.command(goal)
        last_goal = np.array(goal)
        last_send_time = now
        if record:
            record(clock.monotonic() - began, source_t, stage, q, r["position"], goal)
        clock.sleep(.02)
        return q, r

    def endpoint_reached(q, r):
        tcp = forward_kinematics(np.radians(q), r["position"] / 1000, plan["config_used"])["tcp"]
        if np.linalg.norm(tcp[:3, 3] * 1000 - plan["target_mm"]) > 2:
            return False
        axis = plan.get("target_axis_cf")
        return axis is None or tcp[:3, 2] @ axis >= math.cos(math.radians(2))

    def timed_stage(index):
        segment = plan["segments"][index]
        start = clock.monotonic()
        duration = segment["end_s"] - segment["start_s"]
        previous = start
        while True:
            now = clock.monotonic()
            if now - previous > .15:
                raise MotionFault("Control loop missed its timing deadline")
            previous = now
            elapsed = now - start
            source_t = segment["start_s"] + min(elapsed, duration)
            expected_r, target = motion.sample(source_t)
            q, r = step(target, index, source_t, fixed_rail=expected_r)
            if elapsed >= duration and np.max(np.abs(target-q)) < .4:
                check_tcp = fixed_rail_plan or (sequence_leg and index == len(plan["segments"]) - 1)
                if not check_tcp or endpoint_reached(q, r):
                    return
            if elapsed > duration + 2:
                raise MotionFault("Arm did not settle at the stage endpoint")

    def rail_stage(index, profile):
        segment = plan["segments"][index]
        rail_start, q_start = motion.sample(segment["start_s"])
        rail_end, q_end = motion.sample(segment["end_s"])
        direction = 1 if rail_end > rail_start else -1
        before = rail.read()
        if before["moving"] or abs(before["position"] - rail_start) > .5:
            raise MotionFault("Rail is not stationary at the stage start")
        rail.configure(profile)
        rail.move(rail_end)
        start = clock.monotonic()
        last_progress = start
        previous_distance = direction * (before["position"] - rail_start)
        previous_tick = start
        while True:
            now = clock.monotonic()
            if now - previous_tick > .15:
                raise MotionFault("Rail-following control loop missed its deadline")
            previous_tick = now
            r = rail.read()
            distance = direction * (r["position"] - rail_start)
            if distance < previous_distance - .2 or distance > profile["distance_mm"] + .3:
                raise MotionFault("Rail reversed or overshot the reviewed path")
            if distance > previous_distance + .04:
                previous_distance = distance
                last_progress = now
            if r["moving"] and now - last_progress > .8:
                raise MotionFault("Rail stopped making progress")
            source_t = segment["start_s"] + rail_time(profile, distance)
            fraction = np.clip(distance / profile["distance_mm"], 0, 1)
            target = q_start + (q_end - q_start) * fraction
            q, current_rail = step(target, index, source_t)
            if not r["moving"] and abs(r["position"] - rail_end) <= .15 and np.max(np.abs(target-q)) < .4:
                if not sequence_leg or index < len(plan["segments"]) - 1 or endpoint_reached(q, current_rail):
                    return
            if now - start > profile["duration_s"] * 1.5 + 2:
                raise MotionFault("Rail stage timed out")

    if sequence_leg:
        for index, segment in enumerate(plan["segments"]):
            if "rail_profile" in segment:
                rail_stage(index, segment["rail_profile"])
            else:
                timed_stage(index)
    else:
        timed_stage(0)
        if not fixed_rail_plan:
            rail_stage(1, plan["retiming"]["rail_profile"])
            if not hover_only:
                timed_stage(2)
    arm.hold()
    return clock.monotonic() - began


def halt(arm, rail):
    failures = []
    for action in (rail.stop, arm.hold):
        try:
            action()
        except Exception as error:
            failures.append(str(error))
    return failures


def execute_guarded(plan, arm, rail, **kwargs):
    try:
        return execute_motion(plan, arm, rail, **kwargs)
    except BaseException:
        failures = halt(arm, rail)
        print(f"중단: 레일 STOP + 팔 현재 자세 유지 시도. 결과: {failures or '전송 완료'}", flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=SETTINGS / "manibox_test_path.json")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--execute", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    parser.add_argument("--can", default="can0")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--initialize-zero", action="store_true", help="If needed, INIT at the physically confirmed 0 mm position")
    parser.add_argument("--hover-only", action="store_true", help="Finish at (300,300,20) mm, before floor contact")
    parser.add_argument("--return-to-start", action="store_true", help="Retrace the reviewed path from the contact pose to the saved start")
    parser.add_argument("--measured-rail-mm", type=float, help="Set the coordinate of an uninitialized rail from a physical measurement")
    args = parser.parse_args()
    if args.return_to_start and (args.initialize_zero or args.hover_only):
        parser.error("--return-to-start cannot be combined with --initialize-zero or --hover-only")
    if args.measured_rail_mm is not None and not (args.execute and args.return_to_start):
        parser.error("--measured-rail-mm requires --execute --return-to-start")
    source = json.loads(args.plan.read_text())
    if source["config_used"] != load_config():
        raise MotionFault("Installation config changed; rebuild and review the path")
    fixed_rail = source.get("motion_type") == "fixed_rail_tcp"
    clearance = FLOOR_CLEARANCE_M if fixed_rail else 0
    if fixed_rail:
        if args.return_to_start or args.hover_only or args.duration is not None:
            parser.error("A fixed-rail TCP plan uses its stored duration and does not use return or hover flags")
        plan = source
        motion = Motion(plan)
        if (len(plan["segments"]) != 1 or len(motion.times) < 2 or motion.times[0] != 0
                or motion.times[-1] != plan["duration_s"] or np.any(motion.rail != 0)
                or plan["segments"][0]["start_s"] != 0
                or plan["segments"][0]["end_s"] != plan["duration_s"]):
            raise MotionFault("Invalid fixed-rail trajectory")
        poses = np.array([forward_kinematics(np.radians(q), 0, plan["config_used"])["tcp"][:3, 3] * 1000
                          for q in motion.q])
        dt = np.diff(motion.times)
        if (np.max(np.abs(np.diff(motion.q, axis=0)) / dt[:, None]) > JOINT_SPEED_DEG_S + .01
                or np.max(np.linalg.norm(np.diff(poses, axis=0), axis=1) / dt) > TCP_SPEED_MM_S + .01
                or np.linalg.norm(poses[-1] - plan["target_mm"]) > .1):
            raise MotionFault("Fixed-rail trajectory exceeds its speed limits or misses the target")
    else:
        if source.get("target_mm") != [300, 300, 0]:
            raise MotionFault("Unrecognized trajectory type")
        duration = args.duration if args.duration is not None else 30
        plan = reverse_plan(source, duration) if args.return_to_start else retime_plan(source, duration)
    if args.measured_rail_mm is not None and (not math.isfinite(args.measured_rail_mm)
            or abs(args.measured_rail_mm - plan["initial_rail_mm"]) > .15):
        raise MotionFault(f"Measured rail position must match the reviewed start ({plan['initial_rail_mm']:g} mm, ±0.15 mm)")
    output = args.output
    if output is None and not fixed_rail:
        output = SETTINGS / ("manibox_test_return.json" if args.return_to_start else "manibox_test_path_30s.json")
    if output is not None:
        output.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    print(json.dumps({"duration_s": plan["duration_s"], "speed_report": plan["speed_report"],
                      "rail_profile": plan.get("retiming", {}).get("rail_profile"),
                      "plan": str(output or args.plan)}, ensure_ascii=False, indent=2))
    if not (args.execute or args.preflight):
        print("오프라인 준비 완료. 장비 연결 및 이동 명령 없음.")
        return
    # This lock also protects preflight port ownership. Other applications must
    # not share the CAN controller or the Arduino serial port during a test.
    lockfile = open("/tmp/manibox_cartesian_test.lock", "w")
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    arm = rail = None
    try:
        arm = PiperArm(args.can)
        actual_q = arm.ready()
        _, expected_q = Motion(plan).sample(0)
        if np.max(np.abs(actual_q - expected_q)) > .5:
            raise MotionFault(f"Actual start differs from preview (>0.5°): {np.round(actual_q-expected_q, 3)}")
        print("시리얼 연결 시 아두이노가 리셋될 수 있습니다(흡착 OFF·소프트웨어 영점 해제). 무부하 테스트용입니다.", flush=True)
        rail = SerialRail(args.port)
        if not rail.state["initialized"] and args.execute and args.initialize_zero:
            rail.initialize_zero()
        if not rail.state["initialized"] and args.measured_rail_mm is not None:
            rail.initialize_measured(args.measured_rail_mm)
        if not rail.state["initialized"] and args.return_to_start:
            raise MotionFault("복귀 시작점의 레일 좌표가 초기화되지 않았습니다. 실제 위치 확인 후 --measured-rail-mm 값을 지정하세요.")
        if rail.state.get("random"):
            raise MotionFault("Rail random test is active")
        rail.start_feedback()
        time.sleep(.1)
        validate_start(Motion(plan), arm.read(), rail.read())
        model = Planner({"joint_deg": arm.read().tolist(), "initial_rail_mm": 0})
        for point in plan["points"]:
            state = np.r_[point["rail_mm"] / 1000, np.radians(point["q_deg"])]
            if not model.valid(state, clearance):
                raise MotionFault("Stored plan no longer passes the reference collision model")
        print("시작 자세·CAN 상태·레일 위치·참고 모델 경로 점검 통과.", flush=True)
        if args.preflight:
            print("점검만 완료. 모터 명령·레일 이동·영점 변경 없음.")
            return
        print("3초 후 시작합니다. 중단: Ctrl+C. 현장 비상정지는 별도로 사용할 수 있어야 합니다.", flush=True)
        for _ in range(3):
            time.sleep(1)
        validate_start(Motion(plan), arm.read(), rail.read())
        log_dir = ROOT / "logs/manibox_tests"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
        logfile = log_dir / f"{stamp}.csv"
        with logfile.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["elapsed_s", "plan_s", "stage", "rail_mm", *[f"actual_j{i}_deg" for i in range(1,7)], *[f"command_j{i}_deg" for i in range(1,7)], "tcp_x_mm", "tcp_y_mm", "tcp_z_mm"])
            last_report = -math.inf
            def record(elapsed, source_t, stage, q, r, goal):
                nonlocal last_report
                tcp = forward_kinematics(np.radians(q), r/1000, plan["config_used"])["tcp"][:3,3]*1000
                writer.writerow([elapsed, source_t, stage, r, *q, *goal, *tcp])
                if elapsed - last_report >= 1:
                    print(f"{elapsed:5.1f}s · 단계 {stage+1}/{len(plan['segments'])} · 레일 {r:.2f} mm · TCP {np.round(tcp,1).tolist()} mm", flush=True)
                    stream.flush()
                    last_report = elapsed
            def guard(q, r, stage):
                return model.valid(np.r_[r/1000, np.radians(q)], clearance)
            actual_duration = execute_guarded(plan, arm, rail, guard=guard, record=record, hover_only=args.hover_only)
        print(f"완료: 이동 시간 {actual_duration:.2f}s / 로그 {logfile}", flush=True)
    finally:
        if rail:
            try:
                rail.restore()
            except Exception as error:
                print(f"레일 속도 설정 복원 실패: {error}", file=sys.stderr)
            try:
                rail.close()
            except Exception as error:
                print(f"시리얼 연결 종료 실패: {error}", file=sys.stderr)
        if arm:
            try:
                arm.close()
            except Exception as error:
                print(f"CAN 연결 종료 실패: {error}", file=sys.stderr)
        lockfile.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (MotionFault, ValueError, OSError) as error:
        print(f"중단: {error}", file=sys.stderr)
        raise SystemExit(1)
