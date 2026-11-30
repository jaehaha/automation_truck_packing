"""팔 (Piper 6자유도) 장치 인터페이스.

같은 메서드 집합을 실물용과 시뮬레이션용으로 둔다. ../../pipeline/details_by_modules/unified.md §3 참고.

  read()        -> 현재 관절 각도 q (rad, 길이 6)
  command(q)    -> 목표 관절 각도 보내기 (q 는 길이 6, 안전 한계 안)

Robot (manager/robot.py) 이 이 장치를 가져다 쓴다. 보간·안전 검사는 Robot 쪽에서 한다.
"""
from __future__ import annotations

import contextlib
import math
import sys
import struct
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


MOTION_LOCK = Path("/tmp/manibox_cartesian_test.lock")
JOINT_LO = np.radians([-150, 0, -170, -100, -70, -170])
JOINT_HI = np.radians([150, 180, 0, 100, 70, 170])


class MotionFault(RuntimeError):
    pass


def can_move_j_ready(status):
    return status[:3] == b"\x01\x00\x01" and status[6:8] == b"\x00\x00"


def move_j_mode_payload(speed_percent):
    return bytes([1, 1, speed_percent, 0, 0, 0, 0, 0])


class Arm(ABC):
    LIMITS = np.array([
        [-2.6179938, 2.6179938],   # joint1
        [0.0, 3.1415926],          # joint2
        [-2.9670597, 0.0],         # joint3
        [-1.7453292, 1.7453292],   # joint4
        [-1.2217304, 1.2217304],   # joint5
        [-2.0943951, 2.0943951],   # joint6
    ])

    @abstractmethod
    def read(self) -> np.ndarray: ...
    @abstractmethod
    def command(self, q: np.ndarray) -> None: ...

    def _check(self, q):
        q = np.asarray(q, float)
        if q.shape != (6,):
            raise ValueError(f"관절 각도는 길이 6 이어야 한다: {q.shape}")
        lo, hi = self.LIMITS[:, 0], self.LIMITS[:, 1]
        if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            raise ValueError(f"관절 한계 초과: q={q.tolist()}")
        return q


class SimArm(Arm):
    """MuJoCo 모델의 `ctrl[1:7]` 을 통해 팔을 움직인다. ctrl 7개 중 0번은 레일, 1~6번이 조인트."""

    def __init__(self, model, data):
        self.m, self.d = model, data

    def read(self):
        return self.d.qpos[1:7].copy()

    def command(self, q):
        q = self._check(q)
        self.d.ctrl[1:7] = q
        self.d.qpos[1:7] = q


class RealArm(Arm):
    """실물 Piper. piper_sdk C_PiperInterface_V2 로 CAN 을 쓴다.
    아직 미구현 — piper_keyboard.py 가 "한 관절씩 보간해서 움직이는" 참고 예시다.

    TODO: command() 안에서 piper.MotionCtrl_2(0x01, MOVE_J, self._speed_percent, 0x00) 로
          모터 속도 비율 전달. self._speed_percent 는 Robot.follow 가 set_speed_percent() 로 설정.
    """

    def __init__(self, can: str = "can0"):
        raise NotImplementedError("실물 팔은 아직 연결 안 함. SimArm 을 쓴다.")

    def read(self):
        raise NotImplementedError

    def command(self, q):
        raise NotImplementedError

    def set_speed_percent(self, pct: int):
        """Robot.follow 가 호출 — MotionCtrl_2 로 넘길 Piper 모터 속도 비율 (1-100)."""
        self._speed_percent = int(pct)


class DualArm(Arm):
    """실물과 시뮬 양쪽에 같은 명령 (타이밍 A). 상태(read) 는 실물 기준."""

    def __init__(self, real: Arm, sim: Arm):
        self.real, self.sim = real, sim

    def read(self):
        return self.real.read()

    def command(self, q):
        q = self._check(q)
        self.real.command(q)
        self.sim.command(q)

    def set_speed_percent(self, pct: int):
        if hasattr(self.real, "set_speed_percent"):
            self.real.set_speed_percent(pct)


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

    def read(self, require_enabled=True):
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
        if not can_move_j_ready(status):
            raise MotionFault(f"Arm must already be CAN/MOVE_J, fault-free: {status.hex()}")
        for ident in range(0x261, 0x267):
            if ident not in frames or now - frames[ident][0] > .7 or len(frames[ident][1]) != 8:
                raise MotionFault(f"Missing/stale motor status {ident:#x}")
            foc = frames[ident][1][5]
            if foc & ~0x40:  # Any FOC fault bit (undervoltage, overtemp, overcurrent, collision, stall...).
                raise MotionFault(f"Motor faulted: {ident:#x}, {frames[ident][1].hex()}")
            if require_enabled and foc != 0x40:
                raise MotionFault(f"Motor not enabled: {ident:#x}, {frames[ident][1].hex()}")
        q = np.array([value / 1000 for ident in (0x2A5, 0x2A6, 0x2A7)
                      for value in struct.unpack(">ii", frames[ident][1])])
        self.last_q = q.copy()
        return q

    def motors_enabled(self):
        with self.lock:
            frames = dict(self.frames)
        return all(ident in frames and frames[ident][1][5] == 0x40 for ident in range(0x261, 0x267))

    def enable(self, timeout=5.0):
        """6축 모터 enable (piper_sdk EnableArm(7) 과 같은 0x471 [7, 0x02] 프레임).

        enable 직후 팔이 튀지 않도록 매 시도마다 현재 실측 자세를 목표로 먼저 보낸다.
        이미 enable 돼 있으면 아무것도 보내지 않는다.
        """
        until = time.monotonic() + timeout
        while True:
            try:
                q = self.read(require_enabled=False)
            except MotionFault:
                if time.monotonic() >= until:
                    raise
                time.sleep(.05)
                continue
            if self.motors_enabled():
                return q
            if time.monotonic() >= until:
                with self.lock:
                    status = {f"{i:#x}": self.frames[i][1][5] for i in range(0x261, 0x267) if i in self.frames}
                raise MotionFault(f"모터 enable 실패 (비상정지/티칭 모드 확인): FOC status {status}")
            self.command(q)
            self.bus.send(self.can.Message(arbitration_id=0x471, data=bytes([7, 0x02, 0, 0, 0, 0, 0, 0]),
                                           is_extended_id=False), timeout=.03)
            time.sleep(.05)

    def disable(self, timeout=3.0):
        """6축 모터 disable (piper_sdk DisableArm(7) 과 같은 0x471 [7, 0x01] 프레임).

        주의: 힘이 풀리므로 팔이 중력으로 떨어질 수 있다. 호출 전 팔을 받치거나 안전 자세에 둘 것.
        보낸 뒤 새로 들어온 0x261~0x266 상태에서 enable 비트(0x40)가 모두 꺼질 때까지 확인한다.
        """
        started = time.monotonic()
        until = started + timeout
        while True:
            self.bus.send(self.can.Message(arbitration_id=0x471, data=bytes([7, 0x01, 0, 0, 0, 0, 0, 0]),
                                           is_extended_id=False), timeout=.03)
            time.sleep(.05)
            if self.error:
                raise MotionFault(f"CAN receive failed: {self.error}")
            with self.lock:
                frames = dict(self.frames)
            status = {ident: frames[ident][1][5] for ident in range(0x261, 0x267)
                      if ident in frames and frames[ident][0] > started and len(frames[ident][1]) == 8}
            if len(status) == 6 and not any(foc & 0x40 for foc in status.values()):
                return
            if time.monotonic() >= until:
                shown = {f"{ident:#x}": f"{foc:#04x}" for ident, foc in status.items()}
                raise MotionFault(f"모터 해제 확인 실패 (상태 피드백 확인): FOC status {shown}")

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
            payload = move_j_mode_payload(self.speed_percent)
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


def speed_percent_for(speed_deg_s):
    """PiPER 펌웨어 MOVE_J 속도 비율. 실제 속도는 보간 명령이 정하므로 펌웨어가 병목이 되지 않게
    요청 속도에 비례해 올린다: 30 deg/s → 100 % (piper_keyboard 와 같음), 하한 20 %."""
    return int(min(100, max(20, math.ceil(float(speed_deg_s) / 30 * 100))))


def run_real_skill(channel, name, on_feedback=None, speed_deg_s=30.0):
    """관절 목표 이동 스킬(skills.<name>_real)을 실물에서 실행: 모터 enable → 보간 이동 → 도착 확인."""
    if __package__:
        from . import skills
    else:
        import skills
    skill = getattr(skills, f"{name}_real")
    with real_arm_session(channel, speed_deg_s) as arm:
        skill(arm, on_feedback=on_feedback, speed_deg_s=speed_deg_s)


@contextlib.contextmanager
def real_arm_session(channel, speed_deg_s=30.0):
    """다른 팔 동작과 겹치지 않게 잠근 뒤 PiPER 를 enable 해 넘겨준다. 끝나면 CAN 을 닫는다.
    여러 스킬을 한 번의 enable 로 이어 실행할 때 (test play 등) 쓴다."""
    import fcntl

    with MOTION_LOCK.open("a") as lockfile:
        try:
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise MotionFault("다른 팔 동작이 실행 중입니다.") from None
        arm = PiperArm(channel, speed_percent=speed_percent_for(speed_deg_s))
        try:
            arm.enable()
            yield arm
        finally:
            arm.close()


def run_keyboard(channel, on_feedback=None, speed_deg_s=30.0):
    """GUI 키보드 모드: 모터 enable 후 stdin 명령으로 관절을 조작 (teleop.run). 끝나면 현재 자세 유지."""
    import fcntl

    if __package__:
        from . import teleop
    else:
        import teleop

    with MOTION_LOCK.open("a") as lockfile:
        try:
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise MotionFault("다른 팔 동작이 실행 중입니다.") from None
        arm = PiperArm(channel, speed_percent=speed_percent_for(speed_deg_s))
        try:
            arm.enable()

            def set_speed(v):
                arm.speed_percent = speed_percent_for(v)

            teleop.run(arm.read, arm.command, on_feedback, speed_deg_s, on_speed=set_speed)
        finally:
            try:
                arm.hold()   # 중지·오류·종료 모두 현재 실측 자세에서 멈춤
            except Exception as error:
                print(f"현재 자세 유지 명령 실패: {error}", file=sys.stderr, flush=True)
            arm.close()


def move_joints_to_zero(channel, on_feedback=None, speed_deg_s=30.0):
    """PiPER CAN 연결을 열고 실물 mv_pos 스킬을 실행한다."""
    import fcntl

    if __package__:
        from .skills import mv_pos_real
    else:
        from skills import mv_pos_real

    with MOTION_LOCK.open("a") as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        arm = PiperArm(channel, speed_percent=speed_percent_for(speed_deg_s))
        try:
            arm.enable()
            mv_pos_real(arm, on_feedback=on_feedback, speed_deg_s=speed_deg_s)
        finally:
            arm.close()


def power_off_arm(channel, on_feedback=None, speed_deg_s=30.0):
    """PiPER 를 휴식 자세(skills.POWER_OFF_DEG)로 옮긴 뒤 모터 힘을 푼다 (GUI '모터 해제' 버튼)."""
    import fcntl

    if __package__:
        from .skills import power_off
    else:
        from skills import power_off

    with MOTION_LOCK.open("a") as lockfile:
        try:
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise MotionFault("다른 팔 동작이 실행 중입니다. 먼저 정지한 뒤 해제하세요.") from None
        arm = PiperArm(channel, speed_percent=speed_percent_for(speed_deg_s))
        try:
            power_off(arm, on_feedback=on_feedback, speed_deg_s=speed_deg_s)
        finally:
            arm.close()


class JointMirror:
    """CAN 관절 피드백(0x2A5~0x2A7)만 읽는 수신 전용 리스너 — 시뮬 화면을 실물 각도로 맞출 때 쓴다.

    명령은 절대 보내지 않는다. 어댑터가 없거나 USB 재연결로 소켓이 죽으면 1 초마다 다시 연다.
    latest() 는 세 프레임이 모두 0.25 s 이내일 때만 [j1..j6] (deg) 를 돌려주고, 아니면 None.
    """
    IDS = (0x2A5, 0x2A6, 0x2A7)

    def __init__(self, channel):
        self.channel = channel
        self.frames = {}
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        import can
        filters = [{"can_id": ident, "can_mask": 0x7FF, "extended": False} for ident in self.IDS]
        while not self.done.is_set():
            try:
                bus = can.Bus(interface="socketcan", channel=self.channel, can_filters=filters)
            except Exception:
                self.done.wait(1.0)
                continue
            try:
                while not self.done.is_set():
                    msg = bus.recv(.1)
                    if msg is not None and msg.arbitration_id in self.IDS and len(msg.data) == 8:
                        with self.lock:
                            self.frames[msg.arbitration_id] = (time.monotonic(), bytes(msg.data))
            except Exception:
                self.done.wait(1.0)   # 어댑터 분리·USB 재연결 → 다시 연다
            finally:
                try:
                    bus.shutdown()
                except Exception:
                    pass

    def latest(self, max_age=.25):
        now = time.monotonic()
        with self.lock:
            frames = dict(self.frames)
        if any(ident not in frames or now - frames[ident][0] > max_age for ident in self.IDS):
            return None
        return np.array([value / 1000 for ident in self.IDS
                         for value in struct.unpack(">ii", frames[ident][1])])

    def close(self):
        self.done.set()
        self.thread.join(.5)
