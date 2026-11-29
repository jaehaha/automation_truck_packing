"""No real devices are opened by these tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from cartesian_test_motion import Motion, rail_distance, rail_time, retime_plan, reverse_plan
from run_cartesian_test import (MotionFault, PiperArm, SerialRail, execute_guarded,
                                joint_frames, main, serial_owners, validate_start)

SETTINGS = Path(__file__).resolve().parents[2] / "pipeline/settings"
SOURCE = json.loads((SETTINGS / "manibox_test_path.json").read_text())


class Clock:
    def __init__(self): self.now = 0.0
    def monotonic(self): return self.now
    def sleep(self, seconds): self.now += seconds


class Arm:
    def __init__(self, q): self.q = np.array(q); self.commands = []; self.held = False
    def read(self): return self.q.copy()
    def command(self, q): self.q = np.array(q); self.commands.append(self.q.copy())
    def hold(self): self.held = True


class Rail:
    def __init__(self, clock, speed_factor=1, start_mm=0):
        self.clock = clock; self.speed_factor = speed_factor; self.profile = None
        self.moved_at = None; self.stopped = False; self.moves = []
        self.start_mm = start_mm
    def configure(self, profile): self.profile = profile
    def move(self, target): self.moves.append(target); self.moved_at = self.clock.now
    def read(self):
        elapsed = 0 if self.moved_at is None else (self.clock.now-self.moved_at)*self.speed_factor
        position = self.start_mm
        if self.moved_at is not None:
            direction = 1 if self.moves[-1] > self.start_mm else -1
            position += direction * rail_distance(self.profile, elapsed)
        moving = self.moved_at is not None and elapsed < self.profile["duration_s"] and not self.stopped
        return {"position": position, "moving": moving}
    def stop(self): self.stopped = True


class TestTimingAndExecution(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.plan = retime_plan(SOURCE, 30)

    def test_retime_preserves_geometry_and_endpoint(self):
        self.assertEqual(self.plan["duration_s"], 30)
        self.assertEqual(len(self.plan["points"]), len(SOURCE["points"]))
        for old, new in zip(SOURCE["points"], self.plan["points"]):
            self.assertEqual(old["q_deg"], new["q_deg"])
            self.assertEqual(old["rail_mm"], new["rail_mm"])
            self.assertEqual(old["tcp_mm"], new["tcp_mm"])
        np.testing.assert_allclose(self.plan["points"][-1]["tcp_mm"], [300,300,0], atol=1e-5)

    def test_rail_profile_inverse_and_bounds(self):
        profile = self.plan["retiming"]["rail_profile"]
        for t in np.linspace(0, profile["duration_s"], 501):
            self.assertAlmostEqual(rail_time(profile, rail_distance(profile, t)), t, places=6)
        self.assertLess(profile["speed_mm_s"], 8)

    def test_too_short_duration_rejected(self):
        for duration in (0, 20, float("nan")):
            with self.assertRaises(ValueError): retime_plan(SOURCE, duration)

    def test_30_second_full_execution_uses_one_rail_move(self):
        motion = Motion(self.plan); clock = Clock(); arm = Arm(motion.sample(0)[1]); rail = Rail(clock)
        elapsed = execute_guarded(self.plan, arm, rail, clock=clock)
        self.assertTrue(30 <= elapsed < 30.4)
        self.assertEqual(rail.moves, [120])
        self.assertTrue(arm.held)
        np.testing.assert_allclose(arm.q, motion.sample(30)[1], atol=1e-7)

    def test_return_reverses_rail_direction_and_restores_saved_pose(self):
        plan = reverse_plan(SOURCE, 26)
        motion = Motion(plan)
        clock = Clock()
        arm = Arm(motion.sample(0)[1])
        rail = Rail(clock, start_mm=120)
        visits = []

        def record(elapsed, source_t, stage, q, position, goal):
            visits.append((stage, position))
            if stage == 1:
                np.testing.assert_allclose(goal, motion.rail_follow_q(position))

        elapsed = execute_guarded(plan, arm, rail, clock=clock, record=record)
        self.assertTrue(26 <= elapsed < 26.4)
        self.assertEqual(rail.moves, [0])
        self.assertEqual(visits[0], (0, 120))
        self.assertEqual(visits[-1], (2, 0))
        np.testing.assert_allclose(arm.q, SOURCE["initial_joint_deg"], atol=1e-7)
        self.assertEqual([p["tcp_mm"] for p in plan["points"]],
                         [p["tcp_mm"] for p in reversed(SOURCE["points"])])

    def test_ten_second_return_exceeding_speed_caps_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "기존 속도 한도 초과"):
            reverse_plan(SOURCE, 10)

    def test_slow_rail_feedback_drives_arm_progress(self):
        motion = Motion(self.plan); clock = Clock(); arm = Arm(motion.sample(0)[1]); rail = Rail(clock, .8)
        observations = []
        def record(elapsed, source_t, stage, q, r, goal):
            if stage == 1: observations.append((r, np.array(goal)))
        elapsed = execute_guarded(self.plan, arm, rail, clock=clock, record=record)
        self.assertGreater(elapsed, 33)
        for r, q in observations: np.testing.assert_allclose(q, motion.rail_follow_q(r), atol=1e-10)

    def test_wrong_start_is_not_commanded(self):
        clock = Clock(); arm = Arm(np.array(SOURCE["initial_joint_deg"])+1); rail = Rail(clock)
        with self.assertRaises(MotionFault): validate_start(Motion(self.plan), arm.read(), rail.read())
        self.assertEqual(arm.commands, [])
        self.assertEqual(rail.moves, [])

    def test_fault_stops_rail_and_holds_arm(self):
        motion = Motion(self.plan); clock = Clock(); arm = Arm(motion.sample(0)[1]); rail = Rail(clock)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(MotionFault):
            execute_guarded(self.plan, arm, rail, clock=clock, guard=lambda q,r,stage: stage == 0)
        self.assertTrue(rail.stopped)
        self.assertTrue(arm.held)

    def test_delayed_rail_position_jump_is_not_sent_to_arm(self):
        motion=Motion(self.plan); clock=Clock(); arm=Arm(motion.sample(0)[1]); rail=Rail(clock)
        read=rail.read
        def batched_read():
            state=read()
            state["position"]=math.floor(state["position"]/2)*2
            return state
        import math
        rail.read=batched_read
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(MotionFault,"jumped"):
            execute_guarded(self.plan,arm,rail,clock=clock)
        self.assertTrue(rail.stopped)
        self.assertTrue(arm.held)

    def test_rail_stop_failure_does_not_skip_arm_hold(self):
        motion = Motion(self.plan); clock = Clock(); arm = Arm(motion.sample(0)[1]); rail = Rail(clock)
        rail.stop = lambda: (_ for _ in ()).throw(OSError("serial disconnected"))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(MotionFault):
            execute_guarded(self.plan, arm, rail, clock=clock, guard=lambda *args:False)
        self.assertTrue(arm.held)

    def test_hover_only_omits_floor_contact(self):
        motion = Motion(self.plan); clock = Clock(); arm = Arm(motion.sample(0)[1]); rail = Rail(clock)
        execute_guarded(self.plan, arm, rail, clock=clock, hover_only=True)
        np.testing.assert_allclose(arm.q, motion.sample(self.plan["segments"][2]["start_s"])[1], atol=1e-7)

    def test_default_cli_opens_no_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ["test", "--output", str(Path(directory)/"plan.json")]
            with patch("sys.argv", argv), patch("run_cartesian_test.PiperArm", side_effect=AssertionError("CAN opened")), patch("run_cartesian_test.SerialRail", side_effect=AssertionError("serial opened")), contextlib.redirect_stdout(io.StringIO()):
                main()


class TestFeedbackAndProtocol(unittest.TestCase):
    def test_serial_owner_detected_through_device_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); process=root/"6043"; (process/"fd").mkdir(parents=True)
            (process/"cmdline").write_bytes(b"python\0/home/user/gui.py\0")
            (process/"fd/6").symlink_to("/dev/null")
            alias=root/"device"; alias.symlink_to("/dev/null")
            self.assertEqual(serial_owners(alias,root),["gui.py (PID 6043)"])

    def test_serial_owner_prevents_port_open(self):
        with patch("run_cartesian_test.serial_owners",return_value=["gui.py (PID 6043)"]), self.assertRaisesRegex(MotionFault,"연결 끊기"):
            SerialRail("/dev/ttyACM0")

    def test_current_process_is_not_a_conflicting_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); process=root/str(os.getpid()); (process/"fd").mkdir(parents=True)
            (process/"fd/6").symlink_to("/dev/null")
            self.assertEqual(serial_owners("/dev/null",root),[])

    def test_joint_wire_format_matches_sdk_encoder(self):
        from can import Message
        from piper_sdk.protocol.protocol_v2 import C_PiperParserV2
        from piper_sdk.piper_msgs.msg_v2 import ArmMsgJointCtrl, PiperMessage, ArmMsgType
        parser = C_PiperParserV2(); q = SOURCE["initial_joint_deg"]
        for i, (ident, payload) in enumerate(joint_frames(q)):
            kw = {f"joint_{2*i+1}":round(q[2*i]*1000), f"joint_{2*i+2}":round(q[2*i+1]*1000)}
            kind = getattr(ArmMsgType, ("PiperMsgJointCtrl_12", "PiperMsgJointCtrl_34", "PiperMsgJointCtrl_56")[i])
            message = PiperMessage(type_=kind, arm_joint_ctrl=ArmMsgJointCtrl(**kw)); output = Message()
            parser.EncodeMessage(message, output)
            self.assertEqual((ident, payload), (output.arbitration_id, bytes(output.data)))

    def arm_without_bus(self):
        arm = PiperArm.__new__(PiperArm)
        arm.error = None; arm.foreign = False; arm.lock = threading.Lock(); arm.last_q = None
        now = time.monotonic(); arm.frames = {0x2a1:(now,bytes.fromhex("0100010200000000"))}
        for ident,payload in joint_frames(SOURCE["initial_joint_deg"]): arm.frames[ident+0x150]=(now,payload)
        for ident in range(0x261,0x267): arm.frames[ident]=(now,bytes.fromhex("00e600241d400000"))
        return arm

    def test_each_joint_pair_must_be_fresh(self):
        arm = self.arm_without_bus(); arm.read()
        stamp,payload = arm.frames[0x2a6]; arm.frames[0x2a6]=(stamp-1,payload)
        with self.assertRaisesRegex(MotionFault,"stale CAN frame"): arm.read()

    def test_joint_pair_time_skew_is_rejected(self):
        arm=self.arm_without_bus(); stamp,payload=arm.frames[0x2a6]
        arm.frames[0x2a6]=(stamp-.1,payload)
        with self.assertRaisesRegex(MotionFault,"not synchronized"): arm.read()

    def test_teaching_mode_is_not_overridden_to_hold(self):
        arm = self.arm_without_bus(); stamp,payload=arm.frames[0x2a1]
        arm.frames[0x2a1]=(stamp,bytes([2])+payload[1:])
        with self.assertRaises(MotionFault): arm.hold()

    def test_foreign_controller_is_rejected(self):
        arm=self.arm_without_bus(); arm.foreign=True
        with self.assertRaisesRegex(MotionFault,"Another CAN controller"): arm.read()

    def test_partial_serial_lines_preserve_position(self):
        rail = SerialRail.__new__(SerialRail); rail.buffer=bytearray(); rail.state={}
        class Port:
            data=b"POSITION: 12."
            @property
            def in_waiting(self): return len(self.data)
            def read(self,n): out=self.data[:n];self.data=self.data[n:];return out
        rail.ser=Port(); self.assertEqual(rail._consume(),[])
        rail.ser.data=b"375 mm (estimated)\nSTEPS: 165\n"; rail._consume()
        self.assertEqual(rail.state["position"],12.375)

    def test_manual_mode_switches_only_when_idle(self):
        rail = SerialRail.__new__(SerialRail)
        rail.state = {"moving": True, "mode": "MANUAL"}
        with self.assertRaises(MotionFault):
            rail.select_serial_mode()
        rail.state["moving"] = False
        commands = []

        def exchange(command, expected):
            commands.append((command, expected))
            if command == "MODE SERIAL":
                rail.state["mode"] = "SERIAL"

        rail.exchange = exchange
        rail.select_serial_mode()
        self.assertEqual(commands, [("MODE SERIAL", "MODE: SERIAL"), ("STATUS", "STEPS:")])
        rail.select_serial_mode()
        self.assertEqual(len(commands), 2)

    def test_preflight_restore_writes_no_settings(self):
        rail=SerialRail.__new__(SerialRail); rail.changed=False
        rail.restore()  # No serial object exists; touching it would fail.


if __name__ == "__main__": unittest.main()
