"""공유 시리얼 연결 (레일 + 흡착이 한 아두이노). GUI 전체에서 하나만 둔다."""
from __future__ import annotations

import json
import queue
import threading
import time

from app.paths import DEFAULT_PORT, RAIL_STATE

# 레일을 움직이는 명령 — 보내면 저장된 위치를 "모름" 으로 바꾼다 (도착해 POSITION 이 오면 다시 저장)
RAIL_MOVING_PREFIX = ("MOVE ", "JOG ")
RAIL_MOVING_CMDS = {"H", "HOME", "INIT", "INITIALIZE", "MODE MANUAL", "START", "F", "B"}   # 펌웨어 rail_suction.ino 의 이동 명령


def _save_rail(mm: float | None):
    """mm = None 이면 이동 중/모름. 아두이노는 위치를 기억하지 못하므로 (포트를 열면 리셋) GUI 가 대신 기억한다."""
    try:
        RAIL_STATE.parent.mkdir(exist_ok=True)
        RAIL_STATE.write_text(json.dumps({"mm": mm, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n", encoding="utf-8")
    except OSError:
        pass


def _load_rail():
    """→ 저장된 mm. 파일이 없거나 (처음) 이동 중에 끊겼으면 None — 추측해서 맞추지 않는다 (레일이 실제로 어디 있는지 모름)."""
    try:
        return json.loads(RAIL_STATE.read_text(encoding="utf-8"))["mm"]
    except (OSError, ValueError, KeyError):
        return None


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
            self._restore_rail()
            on_result(True)

        threading.Thread(target=worker, daemon=True).start()

    def _restore_rail(self):
        """아두이노 리셋으로 날아간 레일 위치를 마지막으로 저장한 값으로 되돌린다 (MEASURE). 이동 중에 끊겼으면 하지 않는다."""
        mm = _load_rail()
        if mm is None:
            why = "저장된 위치가 없습니다 (처음)" if not RAIL_STATE.exists() else "마지막 이동이 끝나기 전에 연결이 끊겨 위치를 모릅니다"
            self._log("warn", f"[레일] {why} — 레일을 0 에 두고 Initialize, "
                              "이후 위치는 자동 저장됩니다.\n")
            return
        if not -1000.0 <= mm <= 1000.0:
            self._log("warn", f"[레일] 저장된 위치 {mm} mm 가 범위 밖이라 복원하지 않습니다.\n")
            return
        self._log("note", f"[레일] 저장된 위치 {mm:.1f} mm 로 복원 (MEASURE) — {RAIL_STATE.name}\n")
        self.send(f"MEASURE {mm:.3f}")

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
        if cmd.startswith(RAIL_MOVING_PREFIX) or cmd in RAIL_MOVING_CMDS:
            _save_rail(None)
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
                if line.startswith("POSITION: ") and line.endswith("mm (estimated)"):
                    try:
                        _save_rail(float(line.split()[1]))
                    except ValueError:
                        pass
                self._log("err" if line.startswith("ERROR") else "out", line + "\n")
                if line == "SERIAL READY":   # 연결된 채로 아두이노가 재부팅됨 (전원 껐다 켬) — 부팅 배너 끝 줄
                    self._restore_rail()


LINK = SerialLink()


def release_link(log_q: queue.Queue):
    """서브프로세스가 같은 포트를 열어야 할 때 GUI 연결을 먼저 놓는다."""
    if LINK.connected:
        LINK.disconnect()
        _save_rail(None)   # 서브프로세스가 레일을 직접 움직이면 GUI 는 위치를 모른다
        log_q.put(("note", "GUI 시리얼 연결을 해제하고 실행합니다.\n"))
