"""공유 시리얼 연결 (레일 + 흡착이 한 아두이노). GUI 전체에서 하나만 둔다."""
from __future__ import annotations

import queue
import threading
import time

from app.paths import DEFAULT_PORT


class SerialLink:
    """포트를 열 때마다 아두이노가 리셋되어 레일 INIT / SPEED / ACCEL / 흡착 상태가 날아가므로,
    버튼마다 포트를 여는 대신 여기서 한 번 열어 두고 계속 쓴다. 수신 줄은 지금 보이는 화면의 로그로 보낸다."""

    def __init__(self):
        self.ser = None
        self.port = DEFAULT_PORT
        self.log_q: queue.Queue | None = None
        self._stop = threading.Event()
        self._connecting = False

    @property
    def connected(self) -> bool:
        return self.ser is not None

    @property
    def connecting(self) -> bool:
        return self._connecting

    def attach(self, log_q: queue.Queue):
        self.log_q = log_q

    def _log(self, tag: str, text: str):
        if self.log_q is not None:
            self.log_q.put((tag, text))

    def connect(self, port: str, on_result):
        """백그라운드로 포트 열기 + 리셋 대기. 끝나면 on_result(ok) 를 GUI 스레드 밖에서 호출."""
        if self.connected or self._connecting:
            return
        try:
            import serial
        except ImportError:
            self._log("err", "pyserial 없음 — capstone2 conda 환경에서 실행하세요.\n")
            on_result(False)
            return
        self._connecting = True

        def worker():
            try:
                ser = serial.Serial(port, 115200, timeout=0.2)
            except Exception as e:
                self._log("err", f"포트 열기 실패: {e}\n")
                self._connecting = False
                on_result(False)
                return
            time.sleep(2.0)                     # 포트 열면 아두이노가 리셋됨
            ser.reset_input_buffer()            # 부팅 배너 버림
            self.ser, self.port = ser, port
            self._stop.clear()
            threading.Thread(target=self._reader, daemon=True).start()
            self._connecting = False
            self._log("done", f"[연결됨] {port} — 아두이노 리셋됨.\n")
            on_result(True)

        threading.Thread(target=worker, daemon=True).start()

    def disconnect(self):
        self._stop.set()
        ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
            self._log("note", "[연결 끊김]\n")

    def send(self, cmd: str) -> bool:
        if self.ser is None:
            self._log("warn", "아두이노가 연결되지 않았습니다 · 상단 바의 Arduino 를 클릭하세요.\n")
            return False
        self._log("cmd", f"> {cmd}\n")
        try:
            self.ser.write((cmd + "\n").encode("ascii"))
            self.ser.flush()
            return True
        except Exception as e:
            self._log("err", f"송신 실패: {e}\n")
            return False

    def _reader(self):
        while not self._stop.is_set():
            ser = self.ser
            if ser is None:
                return
            try:
                line = ser.readline().decode("ascii", errors="replace").strip()
            except Exception as e:
                if not self._stop.is_set():
                    self._log("err", f"수신 오류: {e}\n")
                    self.ser = None
                return
            if line:
                self._log("err" if line.startswith("ERROR") else "out", line + "\n")


LINK = SerialLink()


def release_link(log_q: queue.Queue):
    """서브프로세스가 같은 포트를 열어야 할 때 GUI 연결을 먼저 놓는다."""
    if LINK.connected:
        LINK.disconnect()
        log_q.put(("note", "GUI 시리얼 연결을 해제하고 실행합니다.\n"))
