"""개발자 모드 메뉴 + 알고리즘 테스트."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QFileDialog, QMessageBox

from app.paths import DEFAULT_INPUT, DEFAULT_MOVES, PACKING_DIR, SEQUENCE_DIR
from app.ui.screens.base import Screen
from app.ui.screens.execution import plan_moves_argv
from app.ui.widgets import Card, MenuTile, PageHeader, button, hbox, label, line_edit


class DeveloperMenuScreen(Screen):
    title = "개발자 모드"

    def build(self):
        self.outer.addWidget(PageHeader("개발자 모드", "모듈별 테스트와 통합 제어", on_back=lambda: self.nav.go("home")))
        items = (
            ("Algorithm Test", "입력 → 추론 → 완료 알림", "algorithm"),
            ("통합 제어", "카메라 2 대 + 시뮬레이션 + arm / rail / suction / 키보드 / XYZ 한 화면", "integrated"),
        )
        for title, desc, key in items:
            tile = MenuTile(title, desc)
            tile.clicked.connect(lambda k=key: self.nav.go(k))
            self.outer.addWidget(tile)
        self.outer.addStretch(1)


class AlgorithmDevScreen(Screen):
    title = "개발자 — 알고리즘"

    def build(self):
        self.outer.addWidget(PageHeader("알고리즘 개발", "plan_moves.py 추론 · 완료 시 알림", on_back=lambda: self.nav.go("dev_menu")))

        paths = Card("경로")
        self.in_edit = line_edit(str(DEFAULT_INPUT))
        self.out_edit = line_edit(str(DEFAULT_MOVES))
        in_l, out_l = label("입력"), label("출력")
        in_l.setFixedWidth(40); out_l.setFixedWidth(40)
        paths.add(hbox(in_l, self.in_edit, button("찾기…", self._pick_in)))
        paths.add(hbox(out_l, self.out_edit))
        self.outer.addWidget(paths)

        self.skip = QCheckBox("추론 스킵 (기존 출력 그대로)")
        self.motion = QCheckBox("--motion (Piper reach 검증)")
        self.outer.addLayout(hbox(self.skip, self.motion, None))
        self.outer.addLayout(hbox(button("▶  추론", self._run, "primary"), button("■  Stop", self.runner.stop, "danger"), None))
        self.outer.addWidget(self.make_log(), 1)
        self._pending_out: Path | None = None

    def _pick_in(self):
        p, _ = QFileDialog.getOpenFileName(self, "입력 선택", str(SEQUENCE_DIR))
        if p:
            self.in_edit.setText(p)

    def _run(self):
        out_path = Path(self.out_edit.text())
        if self.skip.isChecked():
            if not out_path.exists():
                QMessageBox.critical(self, "출력 없음", f"스킵하려면 파일이 있어야 합니다:\n{out_path}")
                return
            self._notify_done(out_path)
            return
        in_path = Path(self.in_edit.text())
        if not in_path.exists():
            QMessageBox.critical(self, "입력 없음", str(in_path))
            return
        self._pending_out = out_path
        self.runner.start(plan_moves_argv(in_path, out_path, self.motion.isChecked()), cwd=PACKING_DIR)

    def on_done(self):
        if self._pending_out is not None and self._pending_out.exists():
            self._notify_done(self._pending_out)

    def _notify_done(self, out_path: Path):
        QMessageBox.information(self, "추론 완료", f"출력:\n{out_path}")
