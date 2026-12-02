"""통합 제어 — 카메라 2 대(왼쪽 위) + MuJoCo 시뮬(오른쪽 위) + arm/rail/suction/키보드/XYZ 제어 탭(아래) + 로그."""
from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QSplitter, QTabWidget, QWidget
from PySide6.QtCore import Qt

from app.core.serial_link import LINK
from app.ui.screens.base import Screen
from app.ui.screens.panels import (ArmPanelMixin, CameraPanelMixin, KeyboardPanelMixin, RailPanelMixin,
                                   SuctionPanelMixin, XyzPanelMixin)
from app.ui.widgets import PageHeader


class IntegratedScreen(ArmPanelMixin, CameraPanelMixin, RailPanelMixin, SuctionPanelMixin,
                       KeyboardPanelMixin, XyzPanelMixin, Screen):
    title = "개발자 — 통합 제어"
    DEMO_CONNECT_TIMEOUT_S = 40.0
    DEMO_RESET_TIMEOUT_S = 120.0

    def build(self):
        self._init_arm_state()
        self.outer.setContentsMargins(20, 16, 20, 16)
        header = PageHeader("통합 제어", on_back=lambda: self.nav.go("home", dev=True))
        self._build_real_toggle(header)
        self.outer.addWidget(header)

        # ---- 위: 카메라 | 시뮬 ----
        top = QHBoxLayout(); top.setSpacing(14)
        cam_card = self._build_camera_card()
        sim_card = self._build_sim_panel()
        top.addWidget(cam_card, 3)
        top.addWidget(sim_card, 2)

        # ---- 아래: 제어 탭 | 로그 ----
        tabs = QTabWidget()
        for title, builder in (("Arm", self._build_arm_controls), ("Rail", self._build_rail_controls),
                               ("Suction", self._build_suction_controls), ("Keyboard", self._build_keyboard_controls),
                               ("XYZ", self._build_xyz_controls)):
            page = QWidget()
            builder(page)
            tabs.addTab(page, title)
        bottom = QHBoxLayout(); bottom.setSpacing(14)
        bottom.addWidget(tabs, 3)
        bottom.addWidget(self.make_log(), 2)

        top_w, bottom_w = QWidget(), QWidget()
        top_w.setLayout(top); bottom_w.setLayout(bottom)
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(top_w); splitter.addWidget(bottom_w)
        splitter.setStretchFactor(0, 3); splitter.setStretchFactor(1, 2)
        self.outer.addWidget(splitter, 1)

        self._show_sim_pose()

    # ---------- 출력 분배 ----------
    def on_output(self, text: str) -> bool:
        if self._kb_on_output(text):
            return True
        self._arm_on_output(text)
        return False

    def teardown(self):
        self._teardown_keyboard()
        super().teardown()
        self._teardown_camera()
        self._teardown_arm()

    # ---------- 데모 자동 시작 (홈 화면 '데모') ----------
    def demo_auto(self):
        """장치 모두 연결 → 실물 연동 → reset → 데모. 실패하면 로그에 남기고 멈춘다."""
        dv = self.devices
        say = lambda tag, text: self.put(tag, f"[데모] {text}\n")
        if self._busy():
            say("warn", "실행 중인 동작을 먼저 정지하세요."); return
        for device in dv.all_targets():
            if not dv.device_on(device):
                dv.toggle_device(device)
        say("note", "장치 연결 중 (Arduino · PiPER · 카메라)…")
        started = time.monotonic()
        alive = lambda: self.nav.current is self

        def ready():
            link = dv.can_link
            return LINK.connected and link.bus is not None and not link.mode_pending and link.mode_ready

        def wait_connected():
            if not alive():
                return
            if ready():
                say("done", "Arduino · PiPER 연결됨 → 실물 연동")
                self.use_real_call.setChecked(True)
                QTimer.singleShot(500, start_home)
            elif time.monotonic() - started > self.DEMO_CONNECT_TIMEOUT_S:
                link = dv.can_link
                say("err", "장치 연결이 안 돼 데모를 시작하지 않습니다 "
                           f"(Arduino {'OK' if LINK.connected else '안 됨'} · PiPER "
                           f"{'OK' if link.bus is not None and not link.mode_pending else '안 됨'}). "
                           "상단 바에서 연결 상태를 확인한 뒤 ▶ 데모를 누르세요.")
            else:
                QTimer.singleShot(200, wait_connected)

        def start_home():
            if not alive():
                return
            if self._busy():
                QTimer.singleShot(200, start_home); return
            say("note", "reset (레일 0 + 팔 mv_pos)…")
            self._call("reset")
            if self._job_kind != "reset" or not self.runner.is_running():
                say("err", "reset 을 시작하지 못해 데모를 멈춥니다 (위 메시지 참고)."); return
            t0 = time.monotonic()
            QTimer.singleShot(300, lambda: wait_home(t0))

        def wait_home(t0):
            if not alive():
                return
            if self._job_kind == "reset" and self.runner.is_running():
                if time.monotonic() - t0 > self.DEMO_RESET_TIMEOUT_S:
                    say("err", "reset 이 끝나지 않아 데모를 멈춥니다."); return
                QTimer.singleShot(200, lambda: wait_home(t0)); return
            if self._last_job != ("reset", True):
                say("err", "reset 이 정상으로 끝나지 않아 데모를 시작하지 않습니다."); return
            say("done", "reset 완료 → 데모 시작")
            QTimer.singleShot(300, start_demo)

        def start_demo():
            if not alive():
                return
            if self._busy():
                QTimer.singleShot(200, start_demo); return
            self._call("demo")

        QTimer.singleShot(200, wait_connected)
