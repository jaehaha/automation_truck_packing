"""메인 창 — 왼쪽 사이드바(내비게이션) + 상단 장치 바 + 화면 스택."""
from __future__ import annotations

import queue

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from app.core.devices import DEVICES, DeviceManager
from app.core.serial_link import LINK
from app.core.viewer_dock import try_place_viewer
from app.paths import ICON_PATH
from app.ui.screens.base import Screen
from app.ui.screens.developer import AlgorithmDevScreen, DeveloperMenuScreen
from app.ui.screens.execution import ExecutionInferenceScreen, ExecutionInputScreen, ExecutionRunScreen
from app.ui.screens.integrated import IntegratedScreen
from app.ui.screens.welcome import WelcomeScreen
from app.ui.widgets import label, set_class

SCREENS: dict[str, type[Screen]] = {
    "home": WelcomeScreen,
    "exec_input": ExecutionInputScreen,
    "exec_infer": ExecutionInferenceScreen,
    "exec_run": ExecutionRunScreen,
    "dev_menu": DeveloperMenuScreen,
    "algorithm": AlgorithmDevScreen,
    "integrated": IntegratedScreen,
}

# 사이드바 항목 — 모드별 (라벨, 항목 키). 항목 키는 화면 키이거나 "demo" (데모 자동 시작).
NAV_ITEMS = {
    "basic": (("홈", "home"), ("실행", "exec_input"), ("데모 실행", "demo")),
    "dev": (("Algorithm Test", "algorithm"), ("통합 제어", "integrated")),
}
SWITCH_TEXT = {"basic": "개발자 모드로 전환  →", "dev": "←  기본 모드로 전환"}
# 화면 키 → 사이드바 모드 · 켤 항목
SCREEN_MODE = {"dev_menu": "dev", "algorithm": "dev", "integrated": "dev"}
NAV_HIGHLIGHT = {"exec_infer": "exec_input", "exec_run": "exec_input", "dev_menu": None}

MIN_SIZE = {"integrated": (1400, 900)}
DEFAULT_SIZE = (1100, 760)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ManiBox")
        self.resize(*DEFAULT_SIZE)
        self.setMinimumSize(1000, 700)
        if ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.current: Screen | None = None
        self.mode = "basic"
        self.devices = DeviceManager(self._device_log)

        root = QWidget(); root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_sidebar())

        right = QVBoxLayout(); right.setContentsMargins(0, 0, 0, 0); right.setSpacing(0)
        right.addWidget(self._build_device_bar())
        self.stack = QStackedWidget()
        right.addWidget(self.stack, 1)
        outer.addLayout(right, 1)

        self._device_timer = QTimer(self)
        self._device_timer.setInterval(100)
        self._device_timer.timeout.connect(self._refresh_devices)
        self._device_timer.start()
        self.go("home")

    # ---------- 사이드바 ----------
    def _build_sidebar(self) -> QWidget:
        bar = QWidget(); bar.setObjectName("sidebar")
        bar.setFixedWidth(210)
        lay = QVBoxLayout(bar)
        lay.setContentsMargins(14, 22, 14, 18)
        lay.setSpacing(4)
        brand = QLabel("ManiBox"); brand.setObjectName("brand")
        sub = QLabel("Automated Truck Packing"); sub.setObjectName("brandSub")
        lay.addWidget(brand); lay.addWidget(sub)
        lay.addSpacing(18)
        self.nav_buttons: dict[str, QPushButton] = {}
        self.nav_groups: dict[str, list[QWidget]] = {}
        for mode, items in NAV_ITEMS.items():
            group = [label("개발자 모드", "navSection")] if mode == "dev" else []
            for text, key in items:
                b = QPushButton(text); set_class(b, "nav")
                b.setCheckable(True)
                b.setCursor(Qt.PointingHandCursor)
                b.clicked.connect(lambda _=False, k=key: self._nav_clicked(k))
                self.nav_buttons[key] = b
                group.append(b)
            self.nav_groups[mode] = group
            for w in group:
                lay.addWidget(w)
        lay.addStretch(1)
        self.switch_button = QPushButton(); set_class(self.switch_button, "switch")
        self.switch_button.setCursor(Qt.PointingHandCursor)
        self.switch_button.clicked.connect(self.toggle_mode)
        lay.addWidget(self.switch_button)
        self._apply_mode()
        return bar

    def _nav_clicked(self, key: str):
        if key == "demo":
            self.start_demo()
        else:
            self.go(key)

    # ---------- 기본 / 개발자 모드 ----------
    def _apply_mode(self):
        for mode, group in self.nav_groups.items():
            for w in group:
                w.setVisible(mode == self.mode)
        self.switch_button.setText(SWITCH_TEXT[self.mode])

    def toggle_mode(self):
        self.go("dev_menu" if self.mode == "basic" else "home")

    def start_demo(self):
        """홈 '데모' · 사이드바 '데모 실행': 확인 후 통합 제어 화면에서 실물 데모를 자동으로 시작한다."""
        from PySide6.QtWidgets import QMessageBox
        answer = QMessageBox.warning(
            self, "데모",
            "모든 장치를 연결하고 실물 연동으로 바꾼 뒤,\n"
            "reset (레일 0 + 팔 mv_pos) 으로 이동하고 데모를 시작합니다.\n"
            "레일·팔 주변에 사람·물체가 없는지 확인하세요.\n\n진행할까요?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        screen = self.go("integrated", mode="basic", highlight="demo")
        screen.demo_auto()

    # ---------- 장치 바 ----------
    def _build_device_bar(self) -> QWidget:
        bar = QWidget(); bar.setObjectName("deviceBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(20, 10, 20, 10)
        lay.setSpacing(8)
        self.all_button = QPushButton("모두 연결")
        self.all_button.setCursor(Qt.PointingHandCursor)
        self.all_button.clicked.connect(self.devices.toggle_all)
        lay.addWidget(self.all_button)
        lay.addSpacing(6)
        self.chips: dict[str, QPushButton] = {}
        for device in DEVICES:
            chip = QPushButton(device); set_class(chip, "chip")
            chip.setCursor(Qt.PointingHandCursor)
            chip.setToolTip("클릭: 연결 / 다시 클릭: 연결 끊기")
            chip.clicked.connect(lambda _=False, d=device: self.devices.toggle_device(d))
            self.chips[device] = chip
            lay.addWidget(chip, 1)
        return bar

    def _refresh_devices(self):
        for device, (name, state, connected) in self.devices.tick().items():
            chip = self.chips[device]
            chip.setText(f"{'●' if connected else '○'}  {name}  ·  {state}")
            new_state = "on" if connected else ("busy" if self.devices.device_on(device) else "off")
            if chip.property("state") != new_state:
                chip.setProperty("state", new_state)
                chip.style().unpolish(chip); chip.style().polish(chip)
        self.all_button.setText("모두 해제" if self.devices.all_on() else "모두 연결")

    def _device_log(self, tag: str, text: str):
        if self.current is not None:
            self.current.log_q.put((tag, text))

    # ---------- 화면 전환 ----------
    def go(self, key: str, mode: str | None = None, highlight: str | None = "", **kwargs) -> Screen:
        """화면 전환. mode 를 주지 않으면 화면 종류에 따라 기본/개발자 모드가 정해진다."""
        if self.current is not None:
            old = self.current
            old.teardown()
            self.stack.removeWidget(old)
            old.deleteLater()
        screen = SCREENS[key](self, **kwargs)
        self.current = screen
        screen.build()
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)
        LINK.attach(screen.log_q)
        self.setWindowTitle(screen.title)
        self.mode = mode or SCREEN_MODE.get(key, "basic")
        self._apply_mode()
        if highlight == "":
            highlight = NAV_HIGHLIGHT.get(key, key)
        for k, b in self.nav_buttons.items():
            b.setChecked(k == highlight)
        w, h = MIN_SIZE.get(key, (0, 0))
        if w and (self.width() < w or self.height() < h):
            self.resize(max(self.width(), w + 200), max(self.height(), h + 100))
        return screen

    # ---------- MuJoCo 뷰어와 좌우 배치 ----------
    def dock_with_viewer(self, log_q: queue.Queue):
        geo = self.screen().availableGeometry()
        half = geo.width() // 2
        self.setGeometry(geo.x() + 10, geo.y() + 20, half - 20, geo.height() - 60)
        right = (geo.x() + half + 10, geo.y() + 40, geo.width() - half - 30, geo.height() - 100)
        log_q.put(("note", f"런처: 왼쪽 반.  뷰어: 오른쪽 ({right[0]},{right[1]}) 에 {right[2]}×{right[3]} 배치 시도.\n"))
        state = {"ticks": 0}

        def attempt():
            state["ticks"] += 1
            placed = try_place_viewer(*right)
            if placed:
                log_q.put(("note", f"[viewer] {placed}\n")); return
            if state["ticks"] >= 30:
                log_q.put(("warn", "MuJoCo 창을 못 찾음. 수동으로 오른쪽 반에 드래그하세요.\n")); return
            QTimer.singleShot(500, attempt)

        QTimer.singleShot(300, attempt)

    # ---------- 종료 ----------
    def closeEvent(self, event):
        self._device_timer.stop()
        if self.current is not None:
            self.current.teardown()
        self.devices.close()
        LINK.disconnect()
        super().closeEvent(event)
        QApplication.quit()
