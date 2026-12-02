"""모든 화면의 공통 베이스 — 로그 큐 · JobRunner · 100 ms 로그 펌프."""
from __future__ import annotations

import queue

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.core.jobs import JobRunner
from app.core.serial_link import LINK
from app.ui.widgets import LogView, Card


class Screen(QWidget):
    title = "ManiBox"

    def __init__(self, nav, **kwargs):
        super().__init__()
        self.nav = nav                      # MainWindow (go / devices / ...)
        self.devices = nav.devices
        self.kwargs = kwargs
        self.log_q: queue.Queue = queue.Queue()
        self.runner = JobRunner(self.log_q)
        self.log: LogView | None = None
        self._stopped = False
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(24, 20, 24, 20)
        self.outer.setSpacing(14)
        self._pump = QTimer(self)
        self._pump.setInterval(100)
        self._pump.timeout.connect(self._pump_log)
        self._pump.start()
        LINK.attach(self.log_q)             # 아두이노 수신 줄은 지금 화면 로그로

    def build(self):
        raise NotImplementedError

    # ---------- 로그 ----------
    def make_log(self, title: str = "로그") -> Card:
        card = Card(title)
        self.log = LogView()
        card.add(self.log)
        return card

    def put(self, tag: str, text: str):
        self.log_q.put((tag, text))

    def _pump_log(self):
        if self._stopped:
            return
        try:
            while True:
                tag, text = self.log_q.get_nowait()
                if tag in ("out", "err") and self.on_output(text):
                    continue          # 화면이 가로챈 상태 줄 (로그에 남기지 않음)
                if self.log is not None:
                    self.log.append_tagged(tag, text)
                if tag == "done":
                    self.on_done()
        except queue.Empty:
            pass

    def on_output(self, text: str) -> bool:
        """subprocess / 아두이노 한 줄. True 를 돌려주면 로그에 남기지 않는다."""
        return False

    def on_done(self):
        pass

    # ---------- 정리 ----------
    def teardown(self):
        self._stopped = True
        self._pump.stop()
        if self.runner.is_running():
            try:
                self.runner.stop()
            except Exception:
                pass
