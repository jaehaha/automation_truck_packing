"""홈 — 실행 / 개발자 모드 / 데모."""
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
        hero = label("ManiBox", "hero"); hero.setAlignment(Qt.AlignCenter)
        sub = label("Automated Truck Packing", "heroSub"); sub.setAlignment(Qt.AlignCenter)
        col.addWidget(hero)
        col.addWidget(sub)
        col.addSpacing(36)

        btns = QHBoxLayout()
        btns.setSpacing(14)
        btns.setAlignment(Qt.AlignCenter)
        btns.addWidget(button("▶   실행", lambda: self.nav.go("exec_input"), "primary", "hero"))
        btns.addWidget(button("⚙   개발자 모드", lambda: self.nav.go("dev_menu"), "hero"))
        btns.addWidget(button("◇   데모", self.nav.start_demo, "hero"))
        col.addLayout(btns)
        col.addSpacing(28)
        hint = label("데모: 장치 모두 연결 → 실물 연동 → reset → moves_tmp.json 의 흡착점을 reset → XYZ 이동으로 차례대로\n"
                     "(시뮬로만 보려면 통합 제어에서 실물 연동 없이 ▶ 데모)", "muted")
        hint.setAlignment(Qt.AlignCenter)
        col.addWidget(hint)
        self.outer.addLayout(col)
        self.outer.addStretch(3)

