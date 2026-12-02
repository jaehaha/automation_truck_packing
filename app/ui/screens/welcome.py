"""홈 — 기본 모드 (실행 / 데모) 와 개발자 모드 (Algorithm Test / 통합 제어). go("home", dev=True) 면 개발자 모드."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout

from app.ui.screens.base import Screen
from app.ui.widgets import button, label


class WelcomeScreen(Screen):
    title = "ManiBox"

    def build(self):
        self.outer.addStretch(2)
        col = QVBoxLayout()
        col.setSpacing(6)
        col.setAlignment(Qt.AlignHCenter)
        dev = self.kwargs.get("dev", False)
        self.title = "개발자 모드" if dev else "ManiBox"   # 창 제목 (go 가 build 뒤에 읽는다)
        hero = label(self.title, "hero"); hero.setAlignment(Qt.AlignCenter)
        sub = label("Automated Truck Packing", "heroSub"); sub.setAlignment(Qt.AlignCenter)
        col.addWidget(hero)
        col.addWidget(sub)
        col.addSpacing(36)

        btns = QHBoxLayout()
        btns.setSpacing(14)
        btns.setAlignment(Qt.AlignCenter)
        if dev:
            btns.addWidget(button("Algorithm Test", lambda: self.nav.go("algorithm"), "primary", "hero"))
            btns.addWidget(button("통합 제어", lambda: self.nav.go("integrated"), "hero"))
        else:
            btns.addWidget(button("▶   실행", lambda: self.nav.go("exec_input"), "primary", "hero"))
            btns.addWidget(button("◇   데모", self.nav.start_demo, "hero"))
        col.addLayout(btns)

        col.addSpacing(36)
        switch = button("←  기본 모드로 전환" if dev else "개발자 모드로 전환  →",
                        lambda: self.nav.go("home", dev=not dev), "switch")
        col.addWidget(switch, 0, Qt.AlignCenter)
        self.outer.addLayout(col)
        self.outer.addStretch(3)

