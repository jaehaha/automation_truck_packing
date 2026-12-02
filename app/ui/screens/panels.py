"""통합 제어 화면을 이루는 패널 믹스인들 — arm/sim · camera · rail · suction · keyboard · XYZ.

각 믹스인은 Screen 서브클래스에 섞여 쓰이며 self.put / self.runner / self.devices / self.nav 를 쓴다.
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QInputDialog, QMessageBox, QVBoxLayout,
                               QWidget)

from app.core import simjob
from app.core.devices import CAMERA_ROLES, arduino_port
from app.core.jobs import python_argv
from app.core.serial_link import LINK, release_link
from app.paths import ARM_MAX_SPEED_DEG_S, KB_STORAGE, KB_TARGET_MARKER, ROOT
from app.ui.widgets import Card, ImageView, KeyPad, button, hbox, label, line_edit
from modules.camera.using import devices as camdev


def _float(text: str):
    try:
        return float(text)
    except ValueError:
        return None


# ============================================================
#  Arm — 함수 호출 · 실물 미러링 · MuJoCo 프레임 표시
# ============================================================
class ArmPanelMixin:
    BACKGROUND_JOBS = simjob.BACKGROUND_JOBS
    PLAY_JOBS = simjob.PLAY_JOBS

    def _init_arm_state(self):
        self._sim_frames = None
        self._sim_frame_path: Path | None = None
        self._sim_frame_mtime = None
        self._sim_timer = QTimer(self)
        self._sim_timer.setInterval(50)
        self._sim_timer.timeout.connect(self._poll_sim_frame)
        self._job_kind = None
        self._job_ok = False
        self._last_job = (None, False)
        self._rail_reset_job = False
        self._play_rail = "idle"
        self._play_wait = None

    def _build_sim_panel(self) -> Card:
        card = Card("MuJoCo 시뮬레이션")
        self.sim_preview = ImageView("시뮬레이션 준비 중…")
        card.add(self.sim_preview)
        self.sim_panel = card
        return card

    def _build_real_toggle(self, header):
        """헤더 오른쪽: 실물 연동 체크 + 모터 해제 + 팔 속도."""
        self.use_real_call = QCheckBox("실물 연동 (체크 해제 시 sim 만)")
        self.use_real_call.toggled.connect(self._on_real_toggle)
        header.add_right(self.use_real_call)
        header.add_right(button("모터 해제", self._release_motors))
        header.add_right(label("팔 속도 (deg/s)", "muted"))
        self.arm_speed = line_edit("100.0", 64)
        self.arm_speed.setToolTip(f"0 < v ≤ {ARM_MAX_SPEED_DEG_S:g} · 실물은 관절 최대 속도, 시뮬은 follow 배율로 환산")
        header.add_right(self.arm_speed)

    def _build_arm_controls(self, page: QWidget):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        lay.addWidget(label("함수 호출 테스트", "cardTitle"))
        rows = (
            (("reset", "reset"), ("mv_pos", "mv_pos"), ("approach_to_buffer", "approach_to_buffer"), ("packing", "packing")),
            (("▶  test play", "test_play"), ("align", "align"), ("alignment(unpack)", "alignment_unpack")),
        )
        for row in rows:
            lay.addLayout(hbox(*[button(t, lambda _=False, f=f: self._call(f)) for t, f in row], None))
        cyc = hbox(*[button(t, lambda _=False, f=f: self._call(f), "primary")
                     for t, f in (("▶  적재 사이클", "pack_cycle"), ("▶  하차 사이클", "unload_cycle"), ("▶  데모", "demo"))],
                   16, button("■  중지", self._stop_call, "danger"), None)
        lay.addLayout(cyc)
        lay.addWidget(label("데모 = demo.py (moves_tmp.json 의 점을 reset → XYZ 반복) · 사이클 값은 manager/cycle.json", "muted"))
        lay.addStretch(1)

    # ---------- 제어 ----------
    def _speed_values(self):
        """(speed_deg_s, follow_speed) 또는 None (범위 밖)."""
        speed = _float(self.arm_speed.text())
        if speed is None or not (0 < speed <= ARM_MAX_SPEED_DEG_S):
            self.put("err", f"팔 속도는 0 초과 {ARM_MAX_SPEED_DEG_S:g} deg/s 이하 숫자여야 합니다: {self.arm_speed.text()!r}\n")
            return None
        # Robot.follow 는 speed=1 일 때 0.02 s 마다 최대 0.03 rad (≈86 deg/s) 진행
        return speed, speed / math.degrees(0.03 / 0.02)

    def _busy(self) -> bool:
        return self.runner.is_running() and self._job_kind not in self.BACKGROUND_JOBS

    def _stop_call(self):
        if not self._busy():
            self.put("warn", "중지할 동작이 없습니다." + (" (실물 미러링만 실행 중)" if self.runner.is_running() else "") + "\n")
            return
        if (self._rail_reset_job or self._job_kind in self.PLAY_JOBS) and LINK.connected:
            LINK.send("STOP")
        self.runner.stop()

    def _show_sim_pose(self):
        self._start_sim_job("preview", robot_init="pass", call="pass", mirror=False)

    def _stop_mirror(self):
        if self.runner.is_running() and self._job_kind in self.BACKGROUND_JOBS:
            self.runner.stop(quiet=True)

    def _on_real_toggle(self, checked: bool):
        if checked:
            if not self.runner.is_running():
                self._start_mirror()
        else:
            self._stop_mirror()

    def _start_mirror(self):
        self._start_sim_job("mirror", robot_init="pass", call="while True: on_step(); time.sleep(.05)", mirror=True)

    def _release_wrist_preview(self):
        if self.devices.camera_connected("wrist"):
            self.devices.stop_camera("wrist", join=2.0)
            self.put("note", "GUI wrist 카메라 연결을 해제하고 실행합니다.\n")

    def _release_motors(self):
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 모터를 해제하세요.\n")
            return
        answer = QMessageBox.warning(
            self, "모터 해제",
            "PiPER 를 휴식 자세로 옮긴 뒤 6축 모터의 힘을 풉니다.\n"
            "이동 경로에 사람·물체가 없는지 확인하세요.\n"
            "(이동 중 오류가 나면 힘을 풀지 않고 그 자리에서 멈춥니다.)\n\n진행할까요?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            self._call("power_off", force_real=True)

    def _call(self, func: str, force_real: bool = False):
        if self._busy():
            self.put("warn", "함수 호출 테스트가 실행 중입니다.\n")
            return
        use_real = force_real or self.use_real_call.isChecked()
        speeds = self._speed_values()
        if speeds is None:
            return
        speed_deg_s, follow_speed = speeds
        can = self.devices.can_interface
        link = self.devices.can_link
        if use_real and func in simjob.REAL_SKILLS and link.mode_pending:
            self.put("warn", f"CAN/MOVE_J 전환 결과를 확인한 뒤 {func}를 실행하세요.\n")
            return
        if use_real and func in ("reset", *self.PLAY_JOBS) and not LINK.connected:
            self.put("err", f"실물 {func} 은 레일·흡착도 함께 움직입니다 · 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n")
            return
        if use_real and func in self.PLAY_JOBS and link.mode_pending:
            self.put("warn", f"CAN/MOVE_J 전환 결과를 확인한 뒤 {func} 를 실행하세요.\n")
            return
        self._stop_mirror()
        self._rail_reset_job = use_real and func == "reset"

        if func in ("test_play", "demo", "pack_cycle", "unload_cycle"):
            self._play_rail, self._play_wait = "idle", None
            module = {"test_play": "test_play", "demo": "demo"}.get(func, "cycle")
            if use_real:
                if module == "cycle":
                    self._release_wrist_preview()
                robot_init = f"import {module}\n" + simjob.SHOW_JOINTS_RAIL
                if func == "test_play":
                    call = f"test_play.run_real({can!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r}, on_rail=show_rail)"
                elif func == "demo":
                    call = (f"demo.run_real({can!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r}, "
                            f"on_rail=show_rail, free=s.free)")
                else:
                    mode = func.split("_")[0]
                    call = (f"cycle.run_real({can!r}, {mode!r}, on_feedback=show_joints, "
                            f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail)")
            else:
                robot_init = f"import {module}\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
                if func == "test_play":
                    call = f"test_play.run_sim(robot, speed={follow_speed!r})"
                elif func == "demo":
                    call = f"demo.run_sim(robot, speed={follow_speed!r}, free=s.free)"
                else:
                    call = f"cycle.run_sim(robot, {func.split('_')[0]!r}, speed={follow_speed!r})"
            self._start_sim_job(func, robot_init, call, mirror=use_real, stdin=use_real)
            return

        if "alignment" in func:
            call = f'skills.alignment(robot, "{func.split("_")[1]}", speed={follow_speed!r})'
        else:
            call = f"skills.{func}(robot, speed={follow_speed!r})"
        if use_real and func in simjob.REAL_SKILLS:
            robot_init = (
                "from arm import run_real_skill, power_off_arm\n"
                "    rail_request = [" + repr(self._rail_reset_job) + "]\n"
                "    def show_joints(q_deg):\n"
                "        if rail_request[0]:\n"
                "            rail_request[0] = False\n"
                f"            print({simjob.RAIL_RESET_MARKER!r}, flush=True)\n"
                "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                "        on_step()"
            )
            if func == "power_off":
                call = f"power_off_arm({can!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r})"
            else:
                if func == "align":
                    self._release_wrist_preview()
                call = f"run_real_skill({can!r}, {func!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r})"
        elif use_real:
            release_link(self.log_q)
            robot_init = (f"robot = Robot.dual(s.m, s.d, arduino_port={arduino_port()!r}, "
                          f"can={can!r}, on_step=on_step)")
        else:
            robot_init = f"robot = Robot.sim(s.m, s.d, on_step=on_step, use_camera={'align' in func})"
        self._start_sim_job(func, robot_init, call, mirror=use_real)

    def _start_sim_job(self, kind, robot_init, call, mirror, stdin=False):
        self._sim_timer.stop()
        if self._sim_frames is None:
            self._sim_frames = tempfile.TemporaryDirectory(prefix="manibox-arm-")
        frame_path = Path(self._sim_frames.name) / "frame.ppm"
        script_path = Path(self._sim_frames.name) / f"{kind}.py"
        if kind != "mirror":
            frame_path.unlink(missing_ok=True)
            self.sim_preview.set_text_only("시뮬레이션 준비 중…")
        script_path.write_text(simjob.build_sim_script(kind, robot_init, call, mirror, frame_path,
                                                       self.devices.can_interface))
        self._sim_frame_path = frame_path
        self._sim_frame_mtime = None
        self._job_kind = kind
        self._job_ok = False
        quiet = kind in self.BACKGROUND_JOBS
        if self.runner.start([*python_argv(need_viewer=False), str(script_path)], quiet=quiet, stdin=stdin):
            self._sim_timer.start()
        elif kind != "mirror":
            self.sim_preview.set_text_only("시뮬레이션 실행 실패 · 로그 확인")

    def _poll_sim_frame(self):
        frame_path = self._sim_frame_path
        running = self.runner.is_running()
        try:
            mtime = frame_path.stat().st_mtime_ns
        except FileNotFoundError:
            if not running:
                self.sim_preview.set_text_only("시뮬레이션 화면 생성 실패 · 로그 확인")
        else:
            if mtime != self._sim_frame_mtime and self.sim_preview.set_file(str(frame_path)):
                self._sim_frame_mtime = mtime
        if running:
            return
        self._sim_timer.stop()
        if self._job_kind not in self.BACKGROUND_JOBS:
            self._last_job = (self._job_kind, self._job_ok)
        if self._job_kind == "keyboard" and hasattr(self, "_keyboard_job_ended"):
            self._keyboard_job_ended()
        if self._job_kind != "mirror" and self.use_real_call.isChecked():
            self._start_mirror()

    # ---------- subprocess 출력 ----------
    def _arm_on_output(self, text: str):
        if text.strip() == "OK" and self.runner.is_running():
            self._job_ok = True
        if self._rail_reset_job and text.startswith(simjob.RAIL_RESET_MARKER) and self.runner.is_running():
            LINK.send("MOVE 0.000")
        if self._job_kind in self.PLAY_JOBS and self.runner.is_running():
            self._play_on_line(text.strip())

    def _play_reply(self, ok: bool, reason: str = ""):
        self._play_wait = None
        self.runner.send_line("OK" if ok else f"FAIL {reason}")

    def _play_on_line(self, line: str):
        if line.startswith(simjob.PLAY_PREFIX):
            request = line[len(simjob.PLAY_PREFIX):].split()
            if request[0] == "RAIL_START":
                if LINK.send(f"MOVE {float(request[1]):.3f}"):
                    self._play_rail = "moving"
                    self._play_reply(True)
                else:
                    self._play_reply(False, "아두이노 연결 안 됨")
            elif request[0] == "RAIL_WAIT":
                if self._play_rail == "moving":
                    self._play_wait = "rail"
                elif self._play_rail in ("idle", "done"):
                    self._play_reply(True)
                else:
                    self._play_reply(False, self._play_rail)
            elif request[0] == "SUCTION":
                if LINK.send(request[1]):
                    self._play_wait = f"SUCTION {request[1]}"
                else:
                    self._play_reply(False, "아두이노 연결 안 됨")
            return
        if self._play_rail == "moving":
            if line == "DONE":
                self._play_rail = "done"
            elif line == "STOPPED" or line.startswith("ERROR"):
                self._play_rail = f"레일 {line}"
            if self._play_wait == "rail" and self._play_rail != "moving":
                self._play_reply(self._play_rail == "done", self._play_rail)
        elif self._play_wait and self._play_wait.startswith("SUCTION"):
            if line == self._play_wait:
                self._play_reply(True)
            elif line.startswith("ERROR"):
                self._play_reply(False, f"흡착 {line}")

    def _teardown_arm(self):
        self._sim_timer.stop()
        if self._sim_frames is not None:
            self._sim_frames.cleanup()
            self._sim_frames = None


# ============================================================
#  Camera — 카메라 선택 + 미리보기 2 개
# ============================================================
class CameraPanelMixin:
    UNUSED_CAMERA = "(사용 안 함)"

    def _build_camera_card(self) -> Card:
        card = Card("카메라  ·  wrist / overview")
        self._camera_combos: dict[str, QComboBox] = {}
        self._preview_views: dict[str, ImageView] = {}
        self._preview_titles: dict[str, object] = {}
        self._preview_shown: dict[str, object] = {}

        settings = QHBoxLayout(); settings.setSpacing(8)
        for role in CAMERA_ROLES:
            settings.addWidget(label(role, "muted"))
            combo = QComboBox()
            combo.setMinimumWidth(180)
            combo.currentIndexChanged.connect(lambda _i, r=role: self._camera_selected(r))
            self._camera_combos[role] = combo
            settings.addWidget(combo)
            settings.addSpacing(8)
        settings.addWidget(button("↻", self._refresh_camera_choices, width=36))
        self.aruco_check = QCheckBox("ArUco 인식")
        self.aruco_check.setChecked(self.devices.aruco_enabled)
        self.aruco_check.toggled.connect(lambda on: setattr(self.devices, "aruco_enabled", bool(on)))
        settings.addSpacing(8)
        settings.addWidget(self.aruco_check)
        settings.addStretch(1)
        card.add(settings)

        grid = QGridLayout(); grid.setSpacing(10)
        for column, role in enumerate(CAMERA_ROLES):
            title = label(role, "muted")
            view = ImageView("연결 안 됨 · 상단 바에서 클릭해 연결")
            grid.addWidget(title, 0, column)
            grid.addWidget(view, 1, column)
            grid.setColumnStretch(column, 1)
            self._preview_views[role] = view
            self._preview_titles[role] = title
        grid.setRowStretch(1, 1)
        card.add(grid)
        self._refresh_camera_choices()

        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(33)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self._preview_timer.start()
        return card

    def _refresh_camera_choices(self):
        cams = camdev.list_cameras()
        base = {self.UNUSED_CAMERA: ""}
        for cam in cams:
            base[f"{cam.label} · video{cam.index}"] = cam.key
        for role, combo in self._camera_combos.items():
            key = self.devices.camera_devices[role]
            dev = camdev.resolve(key, cams)
            if dev is not None and dev.key != key:
                key = dev.key
                self.devices.camera_devices[role] = key
            choices = dict(base)
            shown = next((text for text, k in choices.items() if k == key), None)
            if shown is None:
                shown = f"(연결 안 됨) {key.split('|')[0]}"
                choices[shown] = key
            combo.blockSignals(True)
            combo.clear()
            for text, k in choices.items():
                combo.addItem(text, k)
            combo.setCurrentText(shown)
            combo.blockSignals(False)

    def _camera_selected(self, role: str):
        combo = self._camera_combos[role]
        self.devices.camera_devices[role] = combo.currentData() or ""

    def _refresh_preview(self):
        dv = self.devices
        for role, view in self._preview_views.items():
            connected = dv.camera_connected(role)
            self._camera_combos[role].setEnabled(not connected)
            title = dv.camera_titles.get(role, role) if connected else role
            if self._preview_titles[role].text() != title:
                self._preview_titles[role].setText(title)
            if not connected:
                if self._preview_shown.get(role) != "off":
                    view.set_text_only("연결 안 됨 · 상단 바에서 클릭해 연결")
                    self._preview_shown[role] = "off"
                continue
            seq, item = dv.camera_latest.get(role, (0, None))
            if seq == self._preview_shown.get(role):
                continue
            self._preview_shown[role] = seq
            if item is None or isinstance(item, str):
                view.set_text_only(item or "")
            else:
                view.set_rgb(item)

    def _teardown_camera(self):
        self._preview_timer.stop()


# ============================================================
#  Rail
# ============================================================
class RailPanelMixin:
    def _build_rail_controls(self, page: QWidget):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        send = lambda cmd: (lambda: LINK.send(cmd))
        lay.addLayout(hbox(button("Initialize", send("INIT")), button("Home", send("H")),
                           button("■  STOP", send("STOP"), "danger"), button("POS", send("POS")), None))
        self.move_mm = line_edit("100", 80, self._rail_move)
        self.speed_mm = line_edit("300", 80, self._rail_speed)
        self.accel_mm = line_edit("200", 80, self._rail_accel)
        lay.addLayout(hbox(label("MOVE (mm, 0~1000)", "muted"), self.move_mm, button("MOVE", self._rail_move, "primary"),
                           20, label("SPEED (mm/s)", "muted"), self.speed_mm, button("SPEED 설정", self._rail_speed),
                           20, label("ACCEL (mm/s²)", "muted"), self.accel_mm, button("ACCEL 설정", self._rail_accel), None))
        self.measured_mm = line_edit("", 80, self._rail_measure)
        lay.addLayout(hbox(button("노브 수동", send("MODE MANUAL")), button("시리얼 제어", send("MODE SERIAL")),
                           button("노브 값", send("KNOB")), button("상태", send("STATUS")),
                           20, label("실측 위치 (mm)", "muted"), self.measured_mm, button("적용", self._rail_measure), None))
        lay.addLayout(hbox(button("전체 테스트 (test.py rail)", self._rail_full_test),
                           label("※ 실행 시 GUI 아두이노 연결이 자동 해제됩니다", "muted"), None))
        lay.addStretch(1)

    def _rail_move(self):
        mm = _float(self.move_mm.text())
        if mm is None or not (0.0 <= mm <= 1000.0):
            self.put("err", f"MOVE 값은 0 ~ 1000 mm: {self.move_mm.text()!r}\n"); return
        LINK.send(f"MOVE {mm:.3f}")

    def _rail_measure(self):
        mm = _float(self.measured_mm.text())
        if mm is None or not (0.0 <= mm <= 1000.0):
            self.put("err", "실측 위치는 0~1000 mm로 입력하세요.\n"); return
        LINK.send(f"MEASURE {mm:.3f}")

    def _rail_speed(self):
        v = _float(self.speed_mm.text())
        if v is None or not (math.isfinite(v) and v > 0):
            self.put("err", f"SPEED 값은 0 보다 큰 숫자 (mm/s): {self.speed_mm.text()!r}\n"); return
        LINK.send(f"SPEED {v:g}")

    def _rail_accel(self):
        v = _float(self.accel_mm.text())
        if v is None or not (math.isfinite(v) and v > 0):
            self.put("err", f"ACCEL 값은 0 보다 큰 숫자 (mm/s²): {self.accel_mm.text()!r}\n"); return
        LINK.send(f"ACCEL {v:g}")

    def _rail_full_test(self):
        release_link(self.log_q)
        self.runner.start([*python_argv(need_viewer=False), "test.py", "rail", "--port", arduino_port()])


# ============================================================
#  Suction
# ============================================================
class SuctionPanelMixin:
    def _build_suction_controls(self, page: QWidget):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        lay.addWidget(label("흡착 그리퍼 — ON/OFF 는 RealSuction 의 grip()/un_grip() 과 같은 명령", "muted"))
        lay.addLayout(hbox(button("ON  (grip)", lambda: LINK.send("ON"), "primary"),
                           button("OFF  (un_grip)", lambda: LINK.send("OFF")),
                           button("STATUS", lambda: LINK.send("STATUS")), None))
        lay.addStretch(1)


# ============================================================
#  XYZ — 좌표 → 5제약 IK → 레일 + 팔
# ============================================================
class XyzPanelMixin:
    def _build_xyz_controls(self, page: QWidget):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        lay.addWidget(label("XYZ 모드 (접촉면 월드 좌표 → 레일 + 팔)", "cardTitle"))
        self.xyz_edits = {}
        row = []
        for name, default in (("X", "1095"), ("Y", "130"), ("Z", "120")):
            row += [label(f"{name} (mm)", "muted"), line_edit(default, 70, self._goto_xyz)]
            self.xyz_edits[name] = row[-1]
        lay.addLayout(hbox(*row, 12, button("▶  이동", self._goto_xyz, "primary"), button("■  중지", self._stop_call, "danger"),
                           button("reset", lambda: self._call("reset")),
                           button("calibration", self._calibrate_xyz), None))
        self._xyz_cmd = None   # 마지막 실물 XYZ 이동 명령 (X, Y, Z) — calibration 이 쓴다
        lay.addWidget(label(
            "X 레일 방향 (투입 쪽 0 → 안쪽 +) · Y 폭 · Z 바닥판 위 높이. 점 = 흡착컵 접촉면, 공구축은 +X (면 수직, roll 0) 고정. "
            "레일 위치는 IK 해에서 역산되고 점마다 다르다 (0 ~ 1000 mm 밖이면 해 없음). 실물/시뮬은 상단 '실물 연동' 체크. "
            "실물: 팔이 mv_pos 근처여야 하고, 레일 INIT · 아두이노 연결 필요. "
            "순서: 계획 → 시뮬 충돌 검사 → 레일 MOVE (DONE 대기) → pre-place (접촉면 −40 mm) → 5 mm 씩 삽입. "
            "돌아오기는 reset. 시뮬은 MuJoCo 모델값, 실물은 modules/arm/ik/xyz/calib.json 보정값을 쓴다.", "muted", wrap=True))
        lay.addStretch(1)

    def _goto_xyz(self):
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 XYZ 이동을 시작하세요.\n"); return
        try:
            X, Y, Z = (float(self.xyz_edits[k].text()) for k in ("X", "Y", "Z"))
        except ValueError:
            self.put("err", "[xyz] X, Y, Z 는 mm 숫자여야 합니다.\n"); return
        speeds = self._speed_values()
        if speeds is None:
            return
        speed_deg_s, follow_speed = speeds
        use_real = self.use_real_call.isChecked()
        if use_real and not LINK.connected:
            self.put("err", "[xyz] 실물 이동은 레일도 움직입니다 · 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return
        if use_real and self.devices.can_link.mode_pending:
            self.put("warn", "CAN/MOVE_J 전환 결과를 확인한 뒤 XYZ 이동을 실행하세요.\n"); return
        self._stop_mirror()
        self._rail_reset_job = False
        self._play_rail, self._play_wait = "idle", None
        can = self.devices.can_interface
        if use_real:
            robot_init = "import goto_xyz\n" + simjob.SHOW_JOINTS_RAIL
            call = (f"goto_xyz.run_real_gui({can!r}, {X!r}, {Y!r}, {Z!r}, on_feedback=show_joints, "
                    f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail, free=s.free)")
        else:
            robot_init = "import goto_xyz\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
            call = f"goto_xyz.run_sim(robot, {X!r}, {Y!r}, {Z!r}, speed={follow_speed!r}, free=s.free)"
        self.put("note", f"[xyz] {'실물' if use_real else '시뮬'} 이동 → X {X:g} Y {Y:g} Z {Z:g} mm\n")
        self._xyz_cmd = (X, Y, Z) if use_real else None
        self._start_sim_job("goto_xyz", robot_init, call, mirror=use_real, stdin=use_real)

    def _calibrate_xyz(self):
        """마지막 실물 XYZ 이동 지점의 실측 좌표로 calib.json 의 베이스 위치를 고친다 (planner.calibrate). 움직이지 않는다."""
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 calibration 하세요.\n"); return
        if self._xyz_cmd is None or self._last_job != ("goto_xyz", True):
            self.put("err", "[calibration] 마지막으로 끝난 동작이 성공한 실물 XYZ 이동이어야 합니다 (팔이 그 자리에 있어야 함).\n"); return
        X, Y, Z = self._xyz_cmd
        answer = QMessageBox.warning(
            self, "calibration",
            f"마지막으로 이동한 좌표 ({X:g}, {Y:g}, {Z:g}) 의 흡착컵 접촉면 중심을 컨테이너 좌표로 실측해 입력합니다.\n"
            "보정은 calib.json 의 베이스 위치를 바꿔 이후 모든 XYZ 이동에 적용됩니다.\n"
            "공중(상자 없는 자리) 에서 재야 정확합니다. 계속할까요?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        text, ok = QInputDialog.getText(self, "calibration", "실측 X' Y' Z' (mm, 공백 구분)", text=f"{X:g} {Y:g} {Z:g}")
        if not ok:
            return
        try:
            measured = [float(v) for v in text.split()]
            assert len(measured) == 3
        except (ValueError, AssertionError):
            self.put("err", "[calibration] 숫자 세 개 (X' Y' Z') 를 공백으로 구분해 입력하세요.\n"); return
        import sys
        xyz_dir = str(ROOT / "modules" / "arm" / "ik" / "xyz")
        if xyz_dir not in sys.path:
            sys.path.insert(0, xyz_dir)
        import planner
        r = planner.calibrate((X, Y, Z), measured)
        delta = ", ".join(f"{v:+.1f}" for v in r["delta_mm"])
        lines = "\n".join(f"{k}: {r['old'][k]:g} → {r['new'][k]:g}" for k in r["old"])
        self.put("done", f"[calibration] delta ({delta}) mm → calib.json 저장\n{lines}\n")
        QMessageBox.information(self, "calibration 완료", f"delta (mm): {delta}\n\n{lines}\n\n다음 XYZ 이동부터 적용됩니다.")


# ============================================================
#  Keyboard — 팔 · 레일 · 흡착 키 조작
# ============================================================
class KeyboardPanelMixin:
    KB_STEPS_DEG = (0.1, 0.5, 1.0, 2.0, 5.0)
    KB_HELP = ("1~6 관절 선택 · ←/→ 선택 관절 감소/증가 (움직이는 중 반대 키 = 정지) · [ / ] step 감소/증가 · "
               "0 모든 관절 0° · ↑/↓ 레일 +/− (Ctrl+↑/↓ 는 작은 step, 이동 중 반대 키 = 정지, INIT 불필요) · "
               "p 레일 목표 위치로 · o 레일 원점(0 mm)으로 · q 흡착 ON/OFF · Esc 전체 정지 · "
               "Enter 현재 관절값(actual)을 modules/arm/storage.json 에 한 행 추가 · "
               "Shift 지금 wrist 카메라에 보이는 마커를 align 목표로 저장 (실물 모드) · "
               "Ctrl+Shift 컵을 마커에 댄 지금 자세를 align 접촉 자세로 저장")

    def _build_keyboard_controls(self, page: QWidget):
        self._kb_active = False
        self._kb_real = False
        self._kb_joint = 0
        self._kb_step = self.KB_STEPS_DEG.index(1.0)
        self._kb_rail_dir = 0
        self._kb_rail_since = 0.0
        self._kb_rail_mm = None
        self._kb_suction = None
        self._kb_actual = None

        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        self.kb_button = button("키보드 모드 시작", self._toggle_keyboard, "primary")
        self.kb_rail_step = line_edit("100", 60)
        self.kb_rail_fine = line_edit("50", 60)
        self.kb_rail_goto = line_edit("600", 60)
        lay.addLayout(hbox(self.kb_button, 12, label("레일 step (mm)", "muted"), self.kb_rail_step,
                           label("Ctrl+화살표", "muted"), self.kb_rail_fine, label("p 목표 (mm)", "muted"), self.kb_rail_goto,
                           label("팔 속도는 상단 '팔 속도' · 실물/시뮬은 '실물 연동'", "muted"), None))
        self.kb_pad = KeyPad()
        self.kb_pad.keyPressed.connect(self._on_kb_key)
        pad = QVBoxLayout(self.kb_pad)
        pad.setContentsMargins(12, 10, 12, 10)
        pad.setSpacing(4)
        self.kb_status = label("", "mono")
        self.kb_joints = label("goal   -\nactual -", "mono")
        pad.addWidget(self.kb_status)
        pad.addWidget(self.kb_joints)
        pad.addWidget(label(self.KB_HELP, "muted", wrap=True))
        lay.addWidget(self.kb_pad)
        lay.addStretch(1)
        self._kb_update_status()

    def _kb_update_status(self):
        suction = {None: "?", True: "ON", False: "OFF"}[self._kb_suction]
        rail = {0: "정지", 1: "+ 이동 중", -1: "− 이동 중"}[self._kb_rail_dir]
        rail += f" ({self._kb_rail_mm:.1f} mm)" if self._kb_rail_mm is not None else " (위치 ?)"
        self.kb_status.setText(
            f"{'● 켜짐' if self._kb_active else '○ 꺼짐'}   관절 J{self._kb_joint + 1}   "
            f"step {self.KB_STEPS_DEG[self._kb_step]:g}°   레일 {rail}   흡착 {suction}")

    def _toggle_keyboard(self):
        if self._kb_active:
            self._stop_keyboard()
        else:
            self._start_keyboard()

    def _start_keyboard(self):
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 키보드 모드를 시작하세요.\n"); return
        speeds = self._speed_values()
        if speeds is None:
            return
        speed = speeds[0]
        use_real = self.use_real_call.isChecked()
        if use_real and self.devices.can_link.mode_pending:
            self.put("warn", "CAN/MOVE_J 전환 결과를 확인한 뒤 키보드 모드를 시작하세요.\n"); return
        self._stop_mirror()
        can = self.devices.can_interface
        if use_real:
            robot_init = ("from arm import run_keyboard\n"
                          "    def show_joints(q_deg):\n"
                          "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                          "        on_step()")
            call = f"run_keyboard({can!r}, on_feedback=show_joints, speed_deg_s={speed!r})"
        else:
            robot_init = ("import teleop\n"
                          "    def sim_read():\n"
                          "        return np.degrees(s.d.qpos[1:7])\n"
                          "    def sim_command(q_deg):\n"
                          "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                          "        on_step()")
            call = f"teleop.run(sim_read, sim_command, None, {speed!r})"
        self._start_sim_job("keyboard", robot_init, call, mirror=use_real, stdin=True)
        if not self.runner.is_running():
            return
        self._kb_active = True
        self._kb_real = use_real
        self._kb_actual = None
        self.kb_button.setText("키보드 모드 종료")
        self.kb_pad.setFocus()
        if LINK.connected:
            LINK.send("POS")
        self.put("note", f"[키보드] {'실물' if use_real else '시뮬'} 조작 시작 · 키 입력 영역(초록 테두리)을 클릭해 포커스를 두세요.\n")
        self._kb_update_status()

    def _stop_keyboard(self):
        if self._kb_active:
            self._kb_active = False
            if self._kb_rail_dir and LINK.connected:
                LINK.send("STOP")
            self._kb_rail_dir = 0
            if self.runner.is_running() and self._job_kind == "keyboard":
                self.runner.send_line("QUIT")
                for _ in range(20):
                    if not self.runner.is_running():
                        break
                    time.sleep(.05)
                if self.runner.is_running():
                    self.runner.stop()
        self.kb_button.setText("키보드 모드 시작")
        self._kb_update_status()

    def _keyboard_job_ended(self):
        if self._kb_active:
            self.put("warn", "[키보드] 팔 조작 프로세스가 끝나 키보드 모드를 종료합니다.\n")
            self._stop_keyboard()

    def _on_kb_key(self, event):
        if not self._kb_active:
            return
        key = event.key()
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        joint = self._kb_joint
        step = self.KB_STEPS_DEG[self._kb_step]
        if Qt.Key_1 <= key <= Qt.Key_6:
            self._kb_joint = key - Qt.Key_1
        elif key in (Qt.Key_Left, Qt.Key_Right):
            self.runner.send_line(f"STEP {joint + 1} {step if key == Qt.Key_Right else -step:g}")
        elif key == Qt.Key_BracketLeft:
            self._kb_step = max(0, self._kb_step - 1)
        elif key == Qt.Key_BracketRight:
            self._kb_step = min(len(self.KB_STEPS_DEG) - 1, self._kb_step + 1)
        elif key == Qt.Key_0:
            self.runner.send_line("ZERO")
        elif key in (Qt.Key_Up, Qt.Key_Down):
            self._kb_rail(+1 if key == Qt.Key_Up else -1, ctrl)
        elif key == Qt.Key_Q:
            self._kb_toggle_suction()
        elif key == Qt.Key_P:
            self._kb_rail_goto()
        elif key == Qt.Key_O:
            self._kb_rail_goto(0.0)
        elif key in (Qt.Key_Return, Qt.Key_Enter):
            self._kb_save_pose()
        elif key == Qt.Key_Shift:
            if ctrl:
                self._kb_save_contact_pose()
            else:
                self._kb_save_target_marker()
        elif key == Qt.Key_Escape:
            self.runner.send_line("HOLD")
            if LINK.connected and self._kb_rail_dir:
                LINK.send("STOP")
        else:
            return
        self._kb_update_status()

    def _kb_save_pose(self):
        if self._kb_actual is None:
            self.put("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"); return
        path = KB_STORAGE
        try:
            rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            if not isinstance(rows, list):
                raise ValueError("최상위가 배열이 아님")
            rows.append(list(self._kb_actual))
            path.write_text("[\n" + ",\n".join(" " + json.dumps(row) for row in rows) + "\n]\n", encoding="utf-8")
        except (OSError, ValueError) as error:
            self.put("err", f"[키보드] {path.name} 저장 실패 · {error}\n"); return
        text = " ".join(f"{v:7.1f}" for v in self._kb_actual)
        self.put("done", f"[키보드] 저장 #{len(rows)} → {path.name}: {text}\n")

    def _kb_save_target_marker(self):
        if not self._kb_real:
            self.put("warn", "[키보드] 목표 마커 저장은 실물 모드에서만 됩니다.\n"); return
        if self._kb_actual is None:
            self.put("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"); return
        found, w, h, seen = self.devices.camera_markers.get("wrist", ({}, 0, 0, 0.0))
        if not found or time.monotonic() - seen > 0.5:
            self.put("warn", "[키보드] wrist 카메라에 마커가 안 보여 저장하지 않았습니다 "
                             "(wrist 연결 · ArUco 표시 켜기 · 마커가 화면에 있는지 확인).\n"); return
        marker_id, corners = max(found.items(), key=lambda kv: math.dist(kv[1][0], kv[1][2]))
        path = KB_TARGET_MARKER
        try:
            path.write_text(json.dumps({"id": marker_id, "corners_px": corners.round(2).tolist(),
                                        "image_size": [w, h], "q_deg": list(self._kb_actual)}, indent=1) + "\n",
                            encoding="utf-8")
        except OSError as error:
            self.put("err", f"[키보드] {path.name} 저장 실패 · {error}\n"); return
        self.put("done", f"[키보드] 목표 마커 저장 → {path.name}: ID{marker_id} · {w}x{h} · "
                         f"대각선 {math.dist(corners[0], corners[2]):.0f}px · 접촉 자세는 다시 저장해야 합니다 "
                         "(상자를 그대로 두고 컵을 마커에 댄 뒤 Ctrl+Shift)\n")

    def _kb_save_contact_pose(self):
        if not self._kb_real:
            self.put("warn", "[키보드] 접촉 자세 저장은 실물 모드에서만 됩니다.\n"); return
        if self._kb_actual is None:
            self.put("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"); return
        path = KB_TARGET_MARKER
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["contact_q_deg"] = list(self._kb_actual)
            path.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
        except (OSError, ValueError) as error:
            self.put("err", f"[키보드] 접촉 자세 저장 실패 — 먼저 Shift 로 목표 마커를 저장하세요 · {error}\n"); return
        text = " ".join(f"{v:7.1f}" for v in self._kb_actual)
        self.put("done", f"[키보드] 접촉 자세 저장 → {path.name}: {text}\n")

    def _kb_rail(self, direction, fine=False):
        if not LINK.connected:
            self.put("warn", "[키보드] 레일: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return
        if self._kb_rail_dir and time.monotonic() - self._kb_rail_since > 15:
            self._kb_rail_dir = 0
        if self._kb_rail_dir == -direction:
            LINK.send("STOP"); return
        if self._kb_rail_dir == direction:
            return
        step = _float((self.kb_rail_fine if fine else self.kb_rail_step).text())
        limit = 1000.0 if self._kb_rail_mm is not None else 200.0
        if step is None or not (0 < step <= limit):
            self.put("err", f"[키보드] 레일 step 은 0 초과 {limit:g} mm 이하 숫자"
                            + ("" if limit == 1000.0 else " (INIT 전 JOG 한계)") + ".\n"); return
        if self._kb_rail_mm is not None:
            target = min(1000.0, max(0.0, self._kb_rail_mm + direction * step))
            if abs(target - self._kb_rail_mm) < 1e-3:
                self.put("warn", f"[키보드] 레일 끝입니다 ({target:g} mm).\n"); return
            command = f"MOVE {target:.3f}"
        else:
            command = f"JOG {direction * step:+g}"
            self.put("warn", "[키보드] 레일 위치를 모름 (INIT 전?) → JOG 상대 이동 시도. INIT 했다면 Rail 탭 'POS' 로 위치를 받아 오세요.\n")
        if LINK.send(command):
            self._kb_rail_dir = direction
            self._kb_rail_since = time.monotonic()

    def _kb_rail_goto(self, target=None):
        if not LINK.connected:
            self.put("warn", "[키보드] 레일: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return
        if self._kb_rail_dir and time.monotonic() - self._kb_rail_since <= 15:
            LINK.send("STOP"); return
        if target is None:
            target = _float(self.kb_rail_goto.text())
        if target is None or not (0 <= target <= 1000):
            self.put("err", "[키보드] 레일 목표는 0 ~ 1000 mm 숫자.\n"); return
        if self._kb_rail_mm is None:
            self.put("warn", "[키보드] 레일 위치를 모름 — INIT(또는 실측 위치 적용) 후 사용하세요. INIT 했다면 Rail 탭 'POS' 를 한 번 누르세요.\n"); return
        if abs(target - self._kb_rail_mm) < 1e-3:
            self.put("note", f"[키보드] 레일이 이미 {target:g} mm 입니다.\n"); return
        if LINK.send(f"MOVE {target:.3f}"):
            self._kb_rail_dir = 1 if target > self._kb_rail_mm else -1
            self._kb_rail_since = time.monotonic()

    def _kb_toggle_suction(self):
        if not LINK.connected:
            self.put("warn", "[키보드] 흡착: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return
        LINK.send("OFF" if self._kb_suction else "ON")

    def _kb_on_output(self, text: str) -> bool:
        """[KB] 상태 줄은 가로채고(True), 아두이노 응답으로 레일·흡착 상태를 갱신한다."""
        line = text.strip()
        if line.startswith("[KB] "):
            try:
                goal, actual = (part.split("=", 1)[1] for part in line[5:].split())
                fmt = lambda values: " ".join(f"{float(v):7.1f}" for v in values.split(","))
                self._kb_actual = [float(v) for v in actual.split(",")]
                self.kb_joints.setText(f"goal   {fmt(goal)}\nactual {fmt(actual)}")
            except ValueError:
                pass
            return True
        if line in ("DONE", "STOPPED", "ALREADY STOPPED", "RETURNED TO HOME") or line.startswith("ERROR"):
            if not line.startswith("ERROR: Motor busy"):
                self._kb_rail_dir = 0
        if line.startswith("POSITION: "):
            self._kb_rail_mm = _float(line[len("POSITION: "):].split()[0])
        elif line == "INITIALIZED":
            self._kb_rail_mm = 0.0
        elif line == "SUCTION ON":
            self._kb_suction = True
        elif line == "SUCTION OFF":
            self._kb_suction = False
        self._kb_update_status()
        return False

    def _teardown_keyboard(self):
        if self._kb_active:
            self._stop_keyboard()
