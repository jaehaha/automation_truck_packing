"""실행 흐름 — 입력 설정 → 추론 진행 → 적재 실행."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QFileDialog, QMessageBox, QProgressBar, QVBoxLayout

from app.core.jobs import python_argv
from app.core.serial_link import release_link
from app.paths import DEFAULT_INPUT, DEFAULT_MOVES, DEFAULT_PORT, PACKING_DIR, SEQUENCE_DIR
from app.ui.screens.base import Screen
from app.ui.widgets import Card, PageHeader, button, hbox, label, line_edit


def plan_moves_argv(in_path: Path, out_path: Path, motion: bool) -> list[str]:
    argv = [*python_argv(need_viewer=False), "plan_moves.py", "--mode", "big",
            "--manifest", str(in_path), "--out", str(out_path),
            "--plans", "16", "--workers", "16"]
    if motion:
        argv.append("--motion")
    return argv


class ExecutionInputScreen(Screen):
    title = "실행 — 입력 설정"

    def build(self):
        self.outer.addWidget(PageHeader("실행", "입력 시퀀스와 출력 moves 파일을 정한 뒤 추론으로 넘어갑니다.",
                                        on_back=lambda: self.nav.go("home")))

        paths = Card("파일 경로")
        self.in_edit = line_edit(str(DEFAULT_INPUT))
        self.out_edit = line_edit(str(DEFAULT_MOVES))
        in_l, out_l = label("입력"), label("출력")
        in_l.setFixedWidth(40); out_l.setFixedWidth(40)
        paths.add(hbox(in_l, self.in_edit, button("찾기…", self._pick_input)))
        paths.add(hbox(out_l, self.out_edit, button("찾기…", self._pick_output)))
        self.outer.addWidget(paths)

        opts = Card("옵션")
        self.skip = QCheckBox("추론 스킵 (기존 출력 파일을 그대로 사용)")
        self.motion = QCheckBox("모션 검사 (--motion, Piper reach 검증)")
        opts.add(self.skip)
        opts.add(self.motion)
        self.outer.addWidget(opts)

        self.outer.addStretch(1)
        self.outer.addLayout(hbox(None, button("취소", lambda: self.nav.go("home")),
                                  button("다음  →", self._next, "primary")))

    def _pick_input(self):
        p, _ = QFileDialog.getOpenFileName(self, "입력 시퀀스 선택", str(SEQUENCE_DIR), "JSON/CSV (*.json *.csv)")
        if p:
            self.in_edit.setText(p)

    def _pick_output(self):
        p, _ = QFileDialog.getSaveFileName(self, "출력 moves 파일", str(SEQUENCE_DIR), "JSON (*.json)")
        if p:
            self.out_edit.setText(p)

    def _next(self):
        in_path = Path(self.in_edit.text())
        out_path = Path(self.out_edit.text())
        if self.skip.isChecked():
            if not out_path.exists():
                QMessageBox.critical(self, "출력 파일 없음", f"스킵하려면 기존 moves 파일이 있어야 합니다:\n{out_path}")
                return
            self.nav.go("exec_run", moves_path=out_path)
            return
        if not in_path.exists():
            QMessageBox.critical(self, "입력 파일 없음", str(in_path))
            return
        self.nav.go("exec_infer", in_path=in_path, out_path=out_path, motion=self.motion.isChecked())


class ExecutionInferenceScreen(Screen):
    title = "실행 — 추론 진행"

    def build(self):
        self.outer.addWidget(PageHeader("적재 알고리즘 추론 중…", "plan_moves.py 가 끝나면 '다음' 이 활성화됩니다."))

        status = Card()
        self.status = label("추론 시작 중…")
        self.pct = label("…", "big")
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)          # indeterminate
        self.bar.setFixedHeight(8)
        col = QVBoxLayout(); col.setSpacing(10)
        col.addWidget(self.status); col.addWidget(self.pct); col.addWidget(self.bar)
        status.add(col)
        self.outer.addWidget(status)

        self.outer.addWidget(self.make_log(), 1)

        self.btn_next = button("다음  →", self._to_run, "primary")
        self.btn_next.setEnabled(False)
        self.outer.addLayout(hbox(None, button("■  Stop", self.runner.stop, "danger"), self.btn_next))

        self._out_path: Path = self.kwargs["out_path"]
        self.runner.start(plan_moves_argv(self.kwargs["in_path"], self._out_path, self.kwargs.get("motion", False)),
                          cwd=PACKING_DIR)

    def on_done(self):
        self.bar.setRange(0, 100)
        self.bar.setValue(100)
        if self._out_path.exists():
            self.pct.setText("100%")
            self.status.setText("추론 완료 — '다음' 으로 적재 실행으로 이동")
            self.btn_next.setEnabled(True)
        else:
            self.pct.setText("실패")
            self.status.setText("출력 파일이 생성되지 않았습니다 · 로그를 확인하세요")

    def _to_run(self):
        self.nav.go("exec_run", moves_path=self._out_path)


class ExecutionRunScreen(Screen):
    title = "실행 — 적재"

    def build(self):
        self.outer.addWidget(PageHeader("적재 실행", "디지털 트윈 모드 (sim + 실물 동기화) · MuJoCo 뷰어가 자동으로 뜹니다.",
                                        on_back=lambda: self.nav.go("home")))
        self._moves = self.kwargs.get("moves_path", DEFAULT_MOVES)

        info = Card("설정")
        info.add(label(f"moves:  {self._moves}", "mono"))
        info.add(label("모드:  dual (시뮬 + 실물 동기화)"))
        self.outer.addWidget(info)

        hw = Card("하드웨어")
        self.port = line_edit(DEFAULT_PORT, 240)
        self.can = line_edit("can0", 90)
        self.speed = line_edit("1.0", 70)
        hw.add(hbox(label("Arduino port"), self.port, 12, label("CAN"), self.can, 12, label("Speed"), self.speed, None))
        self.outer.addWidget(hw)

        self.outer.addLayout(hbox(button("▶  적재 실행", self._run, "primary"),
                                  button("■  Stop", self.runner.stop, "danger"), None))
        self.outer.addWidget(self.make_log(), 1)

    def _run(self):
        if self.runner.is_running():
            self.put("note", "이전 작업 중지 후 새로 시작 ...\n")
            self.runner.stop()
        release_link(self.log_q)
        argv = [*python_argv(need_viewer=True), "manager/main.py", "--mode", "dual",
                "--moves", str(self._moves), "--speed", self.speed.text(),
                "--port", self.port.text(), "--can", self.can.text()]
        if self.runner.start(argv):
            self.nav.dock_with_viewer(self.log_q)
