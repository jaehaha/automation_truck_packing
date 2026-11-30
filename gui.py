"""ManiBox 런처 — 멀티화면 GUI.

구조 (pipeline/file_call_flow.md ## GUI FLOW 참조):

  [Welcome 화면]
       ├─ 실행 ────────▶ [실행 입력]  ──(다음)──▶ [추론 진행]  ──▶ [적재 실행]
       │                     │        (스킵)           │             (sim 뷰어 자동 띄움)
       │                     └──────────────▶ [적재 실행]
       │
       └─ 개발자 모드 ──▶ [개발자 메뉴]
                              ├─ 알고리즘 개발
                              ├─ arm          (demo 녹화 / 함수 호출 테스트)
                              ├─ suction      (ON/OFF, rail 과 시리얼 연결 공유)
                              ├─ camera       (wrist + overview RGB)
                              ├─ rail         (INIT / MOVE / H / SPEED 직접 명령)
                              └─ 통합 제어    (카메라 2 대 + sim + arm/rail/suction 제어)

실행:
    python gui.py          # tkinter (표준 라이브러리).
"""
from __future__ import annotations

import math
import os
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import ttk, scrolledtext, messagebox, filedialog

from modules.arm.can_link import CanInterfaceDown, FEEDBACK_IDS, PiperCanLink
from modules.camera import devices as camdev

ROOT = Path(__file__).resolve().parent
IS_MAC = sys.platform == "darwin"
ARM_MAX_SPEED_DEG_S = 100.0  # modules/arm/skills.py REAL_MAX_SPEED_DEG_S 와 같게 유지
SEQUENCE_DIR = ROOT / "manager" / "sequence"
DEFAULT_INPUT = SEQUENCE_DIR / "input.json"
DEFAULT_MOVES = SEQUENCE_DIR / "moves.json"
PACKING_DIR = ROOT / "modules" / "packing_algorithm"
ICON_PATH = ROOT / "assets" / "icon.png"

# Linux 에는 Arial / Menlo 가 없고, 한글은 CJK 글꼴이 있어야 보인다 (tk 는 xft 빌드 필요).
UI_FONT = "Arial" if IS_MAC else "Noto Sans CJK KR"
MONO_FONT = "Menlo" if IS_MAC else "Noto Sans Mono CJK KR"


def _apply_fonts(root: tk.Tk) -> None:
    """ttk 위젯 기본 글꼴을 한글 되는 글꼴로. tk 가 noxft 빌드면 한글이 깨진다."""
    import tkinter.font as tkfont
    if not IS_MAC and "Noto Sans CJK KR" not in tkfont.families(root):
        print("[gui] Noto Sans CJK KR 없음 — 한글이 깨질 수 있음", flush=True)
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont",
                 "TkCaptionFont", "TkSmallCaptionFont", "TkIconFont", "TkTooltipFont"):
        try:
            tkfont.nametofont(name, root).configure(family=UI_FONT)
        except tk.TclError:
            pass
    try:
        tkfont.nametofont("TkFixedFont", root).configure(family=MONO_FONT)
    except tk.TclError:
        pass


def _apply_icon(root: tk.Tk) -> None:
    """창 아이콘(assets/icon.png) 적용. Mac Dock 아이콘은 .app 번들 밖에서는 바뀌지 않음."""
    if not ICON_PATH.exists():
        return
    try:
        img = tk.PhotoImage(file=str(ICON_PATH))
        root.iconphoto(True, img)
        root._icon_img = img  # GC 방지
    except tk.TclError as e:
        print(f"[gui] 아이콘 로드 실패: {e}", flush=True)

# ============================================================
#  subprocess 실행 + stdout 스트리밍
# ============================================================
class JobRunner:
    """한 번에 한 작업만 돌아가는 백그라운드 subprocess 매니저."""

    def __init__(self, log_q: queue.Queue):
        self.log_q = log_q
        self.proc: subprocess.Popen | None = None
        self.reader: threading.Thread | None = None

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, argv: list[str], cwd: Path = ROOT, quiet: bool = False, stdin: bool = False) -> bool:
        """quiet=True: 시작 명령·종료 코드를 로그에 남기지 않음 (배경 미러링 등).
        stdin=True: send_line() 으로 subprocess 에 한 줄씩 명령을 보낼 수 있게 파이프를 연다."""
        if self.is_running():
            self.log_q.put(("warn", "이미 작업이 돌고 있습니다. 먼저 Stop 하세요.\n"))
            return False
        if not quiet:
            self.log_q.put(("cmd", f"$ {' '.join(argv)}  (cwd={cwd})\n"))
        try:
            self.proc = subprocess.Popen(
                argv, cwd=str(cwd),
                stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=1, universal_newlines=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except FileNotFoundError as e:
            self.log_q.put(("err", f"실행 파일 못 찾음: {e}\n"))
            self.proc = None
            return False
        self.reader = threading.Thread(target=self._pump, args=(self.proc, quiet), daemon=True)
        self.reader.start()
        return True

    def _pump(self, proc, quiet=False):
        with proc.stdout as stdout:
            for line in stdout:
                self.log_q.put(("out", line))
        rc = proc.wait()
        if not quiet:
            self.log_q.put(("done", f"[종료 코드 {rc}]\n"))

    def send_line(self, text: str) -> bool:
        """stdin=True 로 시작한 작업에 명령 한 줄 전송."""
        proc = self.proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return False
        try:
            proc.stdin.write(text + "\n")
            proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def stop(self, quiet: bool = False):
        if not self.is_running():
            if not quiet:
                self.log_q.put(("warn", "돌고 있는 작업이 없습니다.\n"))
            return
        if not quiet:
            self.log_q.put(("warn", "중지 신호 전송 ...\n"))
        try:
            self.proc.send_signal(signal.SIGTERM)
            for _ in range(30):
                if self.proc.poll() is not None:
                    break
                time.sleep(0.1)
            if self.proc.poll() is None:
                self.proc.kill()
        except Exception as e:
            self.log_q.put(("err", f"stop 실패: {e}\n"))


def python_cmd(need_viewer: bool) -> str:
    """Mac + 뷰어 필요 → mjpython. 그 외 → 현재 python."""
    if IS_MAC and need_viewer and shutil.which("mjpython"):
        return "mjpython"
    return sys.executable


def _front(root: tk.Tk):
    """창을 앞으로 끌어올리고 포커스 주기 — Mac 에서 숨는 문제 대응."""
    root.update_idletasks()
    root.deiconify()
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    root.focus_force()
    if IS_MAC:
        try:
            root.tk.call("::tk::unsupported::MacWindowStyle", "style", root._w,
                         "document", "closeBox collapseBox resizable")
        except tk.TclError:
            pass


# ============================================================
#  뷰어 자동 배치 (Mac: osascript, Linux: wmctrl)
# ============================================================
def dock_launcher_and_viewer(root: tk.Tk, log_q: queue.Queue):
    """런처 왼쪽 반, MuJoCo 뷰어 오른쪽 반."""
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    half = sw // 2
    root.geometry(f"{half - 20}x{sh - 100}+10+20")
    root.update_idletasks()
    right_x = half + 10
    right_w = sw - half - 30
    right_h = sh - 100
    log_q.put(("note",
               f"런처: 왼쪽 반 ({half-20}×{sh-100}).  "
               f"뷰어: 오른쪽 ({right_x},40) 에 {right_w}×{right_h} 배치 시도.\n"))
    state = {"done": False, "ticks": 0}
    def try_position():
        if state["done"]:
            return
        state["ticks"] += 1
        placed = False
        if IS_MAC:
            apple = (
                'set moved to "none"\n'
                'tell application "System Events"\n'
                '  repeat with p in (every process)\n'
                '    try\n'
                '      repeat with w in (every window of p)\n'
                '        try\n'
                '          if name of w contains "MuJoCo" then\n'
                f'            set position of w to {{{right_x}, 40}}\n'
                f'            set size of w to {{{right_w}, {right_h}}}\n'
                '            set moved to (name of p as string)\n'
                '          end if\n'
                '        end try\n'
                '      end repeat\n'
                '    end try\n'
                '  end repeat\n'
                'end tell\n'
                'return moved'
            )
            try:
                r = subprocess.run(["osascript", "-e", apple],
                                   capture_output=True, text=True, timeout=2)
                out = r.stdout.strip()
                if out and out != "none":
                    placed = True
                    log_q.put(("note", f"[viewer] {out} 의 MuJoCo 창을 오른쪽으로 이동\n"))
            except Exception:
                pass
        elif sys.platform.startswith("linux") and shutil.which("wmctrl"):
            try:
                r = subprocess.run(["wmctrl", "-l"], capture_output=True, text=True, timeout=2)
                if "MuJoCo" in r.stdout:
                    subprocess.run(["wmctrl", "-r", "MuJoCo", "-e",
                                    f"0,{right_x},40,{right_w},{right_h}"], timeout=2)
                    placed = True
                    log_q.put(("note", "[viewer] MuJoCo 창을 오른쪽으로 이동\n"))
            except Exception:
                pass
        if placed:
            state["done"] = True
            return
        if state["ticks"] >= 30:
            log_q.put(("warn",
                       "MuJoCo 창을 못 찾음. 수동으로 오른쪽 반에 드래그하세요.\n"))
            return
        root.after(500, try_position)
    root.after(300, try_position)


# ============================================================
#  공유 시리얼 연결 (레일 + 흡착이 한 아두이노)
# ============================================================
DEFAULT_PORT = "/dev/tty.usbmodem0001" if IS_MAC else "/dev/ttyACM0"


class SerialLink:
    """GUI 전체에서 하나만 두는 아두이노 연결. 화면을 옮겨도 유지된다.

    포트를 열 때마다 아두이노가 리셋되어 레일 INIT / SPEED / ACCEL / 흡착 상태가 날아가므로,
    버튼마다 서브프로세스로 포트를 여는 대신 여기서 한 번 열어 두고 계속 쓴다.
    수신 줄은 지금 보이는 화면의 로그(log_q) 로 보낸다.
    """

    def __init__(self):
        self.ser = None
        self.port = DEFAULT_PORT
        self.log_q: queue.Queue | None = None
        self._stop = threading.Event()
        self._connecting = False

    @property
    def connected(self) -> bool:
        return self.ser is not None

    def attach(self, log_q: queue.Queue):
        self.log_q = log_q

    def _log(self, tag: str, text: str):
        if self.log_q is not None:
            self.log_q.put((tag, text))

    def connect(self, port: str, on_result):
        """백그라운드로 포트 열기 + 리셋 대기. 끝나면 on_result(ok) 를 Tk 스레드 밖에서 호출."""
        if self.connected or self._connecting:
            return
        try:
            import serial
        except ImportError:
            self._log("err", "pyserial 없음 — capstone2 conda 환경에서 gui.py 를 실행하세요.\n")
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
            self._log("done", f"[연결됨] {port} — 아두이노 리셋됨: 레일은 INIT 부터.\n")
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
            self._log("warn", "먼저 '연결' 하세요.\n")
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


# ============================================================
#  Screen 기반 전환
# ============================================================
class Screen:
    """모든 화면의 공통 베이스. 모든 위젯은 self.container 아래에 두고,
    destroy 에서 container 하나 삭제로 전부 정리."""

    def __init__(self, root: tk.Tk, nav: "Navigator", **kwargs):
        self.root = root
        self.nav = nav
        self.kwargs = kwargs
        self.log_q: queue.Queue = queue.Queue()
        self.runner = JobRunner(self.log_q)
        self._stopped = False
        self._pump_log_scheduled = False
        # 화면 전체를 감싸는 컨테이너
        self.container = ttk.Frame(root)
        self.container.pack(expand=True, fill="both")

    def build(self):
        raise NotImplementedError

    def destroy(self):
        self._stopped = True
        if self.runner.is_running():
            try:
                self.runner.stop()
            except Exception:
                pass
        try:
            self.container.destroy()
        except Exception:
            pass

    # ---------- 공통: 상단 네비게이션 바 ----------
    def header(self, title: str, back_to=None):
        bar = ttk.Frame(self.container)
        bar.pack(fill="x", padx=10, pady=(10, 4))
        if back_to is not None:
            ttk.Button(bar, text="← 뒤로", width=10,
                       command=lambda: self.nav.go(back_to)).pack(side="left")
        ttk.Label(bar, text=title, font=(UI_FONT, 16, "bold")).pack(side="left", padx=20)

    # ---------- 공통: 아두이노 연결 바 (LINK 공유) ----------
    def make_conn_bar(self, parent=None):
        cfg = ttk.LabelFrame(parent if parent is not None else self.container, text="아두이노 연결")
        cfg.pack(fill="x", padx=10, pady=4)
        r = ttk.Frame(cfg); r.pack(fill="x", padx=8, pady=6)
        ttk.Label(r, text="port").pack(side="left")
        self.port = tk.StringVar(value=LINK.port)
        ttk.Entry(r, textvariable=self.port, width=28).pack(side="left", padx=(4, 16))
        self.btn_conn = ttk.Button(r, width=10, command=self._toggle_conn)
        self.btn_conn.pack(side="left", padx=4)
        self.conn_status = tk.StringVar()
        ttk.Label(r, textvariable=self.conn_status, foreground="#666").pack(side="left", padx=8)
        self._refresh_conn()

    def _refresh_conn(self):
        try:
            if LINK.connected:
                self.btn_conn.config(text="연결 끊기", state="normal")
                self.conn_status.set(f"연결됨: {LINK.port}")
            else:
                self.btn_conn.config(text="연결", state="normal")
                self.conn_status.set("연결 안 됨")
        except tk.TclError:
            pass

    def _toggle_conn(self):
        if LINK.connected:
            LINK.disconnect()
            self._refresh_conn()
            return
        self.btn_conn.config(state="disabled")
        self.conn_status.set("연결 중… (아두이노 리셋 대기 2 s)")
        LINK.connect(self.port.get(),
                     lambda ok: self.root.after(0, self._refresh_conn))

    # ---------- 공통: 로그 영역 ----------
    def make_log(self, parent=None, height=12) -> scrolledtext.ScrolledText:
        parent = parent if parent is not None else self.container
        logf = ttk.LabelFrame(parent, text="로그")
        logf.pack(fill="both", expand=True, padx=10, pady=10)
        log = scrolledtext.ScrolledText(logf, height=height, wrap="word",
                                         font=(MONO_FONT, 10))
        log.pack(fill="both", expand=True, padx=4, pady=4)
        for tag, color in (("cmd", "#005fa3"), ("warn", "#aa6600"),
                           ("err", "#b00020"), ("done", "#2a7a2a"), ("note", "#555555")):
            log.tag_config(tag, foreground=color)
        self.log = log
        LINK.attach(self.log_q)                # 아두이노 수신 줄은 지금 화면 로그로
        self._start_log_pump()
        return log

    def _start_log_pump(self):
        if self._pump_log_scheduled:
            return
        self._pump_log_scheduled = True
        self._pump_log()

    def _pump_log(self):
        if self._stopped:
            return
        try:
            while True:
                tag, text = self.log_q.get_nowait()
                # 아두이노 ERROR 줄은 "err" 태그로 온다 — 화면 상태 추적(레일 대기 등)에도 넘긴다
                if tag in ("out", "err") and hasattr(self, "on_output") and self.on_output(text):
                    continue   # 화면이 가로챈 상태 줄 (로그에 남기지 않음)
                if hasattr(self, "log"):
                    try:
                        self.log.insert("end", text, (tag,))
                        self.log.see("end")
                    except tk.TclError:
                        return
                if tag == "done" and hasattr(self, "on_done"):
                    self.on_done()
        except queue.Empty:
            pass
        if not self._stopped:
            self.root.after(100, self._pump_log)


class Navigator:
    """스크린 전환 — 현재 화면 destroy 후 새 화면 build."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.current: Screen | None = None
        self.can_interface = "can0"
        self.can_link = PiperCanLink()
        self.can_feedback = set()
        # 카메라는 /dev/videoN 번호가 아니라 장치 키로 고른다 (허브 리셋 후 번호가 바뀌어도 같은 카메라).
        # 마지막 선택은 modules/camera/camera_config.json 의 roles.<role>.device 에 저장된다.
        cams = camdev.list_cameras()
        self.camera_devices = {
            role: tk.StringVar(master=root, value=(camdev.saved_key(role) if camdev.saved_key(role) is not None
                                                   else camdev.default_key(role, cams)))
            for role in ("wrist", "overview")
        }
        self.camera_frames = {}        # role -> 마지막 프레임 받은 시각
        self._camera_list = (0.0, cams)   # (갱신 시각, 목록) — 상태바가 매 100 ms 장치를 다시 훑지 않게
        bar = ttk.LabelFrame(root, text="장치 연결 상태")
        bar.pack(fill="x", padx=10, pady=(6, 0))
        self.device_labels = []
        for column in range(4):
            bar.columnconfigure(column, weight=1, uniform="device")
            label = ttk.Label(bar, anchor="center")
            label.grid(row=0, column=column, sticky="ew", padx=4, pady=4)
            self.device_labels.append(label)
        self._refresh_devices()

    def _refresh_devices(self):
        now = time.monotonic()
        statuses = [("Arduino", "연결 완료" if LINK.connected else "연결 안 됨", LINK.connected)]
        name, link = self.can_interface, self.can_link
        received = set()
        if link.bus is not None or link.want_connected:
            try:
                received = link.poll()   # USB 재연결·수신 오류는 내부에서 자동 재연결
            except OSError as error:
                link.disconnect()
                link.events.append(("err", f"[{name}] PiPER CAN 수신 오류 · {error}\n"))
        events, link.events = link.events, []
        if self.current is not None:
            for event in events:
                self.current.log_q.put(event)
        self.can_feedback = received
        connected = len(received) == len(FEEDBACK_IDS)
        if connected:
            state = "연결 완료"
        elif link.bus is None and link.want_connected:
            state = "재연결 대기"
        elif link.bus is not None:
            state = f"피드백 {len(received)}/{len(FEEDBACK_IDS)}"
        else:
            state = "연결 안 됨"
        statuses.append((f"PiPER ({name})", state, connected))

        if now - self._camera_list[0] > 1.0:
            self._camera_list = (now, camdev.list_cameras())
        for role, key_var in self.camera_devices.items():
            if not key_var.get():
                statuses.append((role, "미설정", False))
                continue
            dev = camdev.resolve(key_var.get(), self._camera_list[1])
            if now - self.camera_frames.get(role, 0) < 1:
                state, detected = "영상 수신 중", True
            elif dev is not None:
                state, detected = "장치 감지", True
            else:
                state, detected = "장치 없음", False
            statuses.append((role if dev is None else f"{role} ({dev.label})", state, detected))

        for label, (name, state, connected) in zip(self.device_labels, statuses):
            label.configure(text=f"{name} · {state}", foreground="#2a7a2a" if connected else "#555")
        self._device_after = self.root.after(100, self._refresh_devices)

    def close_devices(self):
        self.root.after_cancel(self._device_after)
        self.can_link.disconnect()

    def go(self, screen_cls, **kwargs):
        if self.current:
            self.current.destroy()
        self.current = screen_cls(self.root, self, **kwargs)
        self.current.build()


# ============================================================
#  화면들
# ============================================================
class WelcomeScreen(Screen):
    """메인화면 — 실행 / 개발자 모드 선택."""

    def build(self):
        self.root.title("ManiBox")

        wrap = (ttk.Frame(self.container))
        wrap.pack(expand=True, fill="both", padx=40, pady=40)

        ttk.Label(wrap, text="ManiBox", font=(UI_FONT, 36, "bold")).pack(pady=(40, 10))
        ttk.Label(wrap, text="Automated Truck Packing",
                  font=(UI_FONT, 14)).pack(pady=(0, 40))

        btns = ttk.Frame(wrap); btns.pack(pady=20)
        ttk.Button(btns, text="▶  실행", width=18,
                   command=lambda: self.nav.go(ExecutionInputScreen)).pack(side="left", padx=10, ipady=10)
        ttk.Button(btns, text="⚙  개발자 모드", width=18,
                   command=lambda: self.nav.go(DeveloperMenuScreen)).pack(side="left", padx=10, ipady=10)


# ---------- 실행 ----------
class ExecutionInputScreen(Screen):
    """실행: 입력/출력 파일 경로 + 추론 스킵."""

    def build(self):
        self.root.title("실행 — 입력 설정")
        self.header("실행 — 입력 설정", back_to=WelcomeScreen)

        box = (ttk.LabelFrame(self.container, text="파일 경로"))
        box.pack(fill="x", padx=10, pady=4)

        r1 = ttk.Frame(box); r1.pack(fill="x", padx=8, pady=6)
        ttk.Label(r1, text="입력:", width=8).pack(side="left")
        self.in_var = tk.StringVar(value=str(DEFAULT_INPUT))
        ttk.Entry(r1, textvariable=self.in_var).pack(side="left", fill="x", expand=True, padx=(4, 4))
        ttk.Button(r1, text="찾기…", command=self._pick_input, width=8).pack(side="left")

        r2 = ttk.Frame(box); r2.pack(fill="x", padx=8, pady=6)
        ttk.Label(r2, text="출력:", width=8).pack(side="left")
        self.out_var = tk.StringVar(value=str(DEFAULT_MOVES))
        ttk.Entry(r2, textvariable=self.out_var).pack(side="left", fill="x", expand=True, padx=(4, 4))
        ttk.Button(r2, text="찾기…", command=self._pick_output, width=8).pack(side="left")

        opts = (ttk.LabelFrame(self.container, text="옵션"))
        opts.pack(fill="x", padx=10, pady=4)
        self.skip = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="추론 스킵 (기존 출력 파일을 그대로 사용)",
                        variable=self.skip).pack(anchor="w", padx=10, pady=8)
        self.motion = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="모션 검사 (--motion, Piper reach 검증)",
                        variable=self.motion).pack(anchor="w", padx=10, pady=4)

        btns = (ttk.Frame(self.container)); btns.pack(fill="x", padx=10, pady=20)
        ttk.Button(btns, text="다음 →", width=14, command=self._next).pack(side="right", padx=8)
        ttk.Button(btns, text="취소", width=10,
                   command=lambda: self.nav.go(WelcomeScreen)).pack(side="right")

    def _pick_input(self):
        p = filedialog.askopenfilename(initialdir=str(SEQUENCE_DIR),
                                        title="입력 시퀀스 선택",
                                        filetypes=[("JSON/CSV", "*.json *.csv")])
        if p: self.in_var.set(p)

    def _pick_output(self):
        p = filedialog.asksaveasfilename(initialdir=str(SEQUENCE_DIR),
                                         title="출력 moves 파일",
                                         defaultextension=".json")
        if p: self.out_var.set(p)

    def _next(self):
        in_path = Path(self.in_var.get())
        out_path = Path(self.out_var.get())
        if self.skip.get():
            if not out_path.exists():
                messagebox.showerror("출력 파일 없음",
                                     f"스킵하려면 기존 moves 파일이 있어야 합니다: {out_path}")
                return
            self.nav.go(ExecutionRunScreen, moves_path=out_path)
            return
        if not in_path.exists():
            messagebox.showerror("입력 파일 없음", f"{in_path}")
            return
        self.nav.go(ExecutionInferenceScreen,
                    in_path=in_path, out_path=out_path, motion=self.motion.get())


class ExecutionInferenceScreen(Screen):
    """추론 진행 — 프로그레스 표시, 완료 시 ExecutionRunScreen 으로."""

    def build(self):
        self.root.title("실행 — 추론 진행")
        self.header("적재 알고리즘 추론 중…", back_to=None)

        info = (ttk.Frame(self.container)); info.pack(fill="x", padx=20, pady=20)
        self.status = tk.StringVar(value="추론 시작 중…")
        ttk.Label(info, textvariable=self.status, font=(UI_FONT, 13)).pack()
        self.pct = tk.StringVar(value="0%")
        ttk.Label(info, textvariable=self.pct, font=(UI_FONT, 24, "bold")).pack(pady=10)

        self.bar = ttk.Progressbar(self.root, mode="indeterminate", length=600)
        self.bar.pack(padx=20, pady=10)
        self.bar.start(15)

        self.make_log(height=12)

        btns = (ttk.Frame(self.container)); btns.pack(fill="x", padx=10, pady=8)
        self.btn_next = ttk.Button(btns, text="다음 →", width=14, state="disabled",
                                    command=self._to_run)
        self.btn_next.pack(side="right", padx=8)
        ttk.Button(btns, text="■ Stop", width=10,
                   command=self.runner.stop).pack(side="right")

        out_path = self.kwargs["out_path"]
        self._out_path = out_path
        argv = [sys.executable, "plan_moves.py", "--mode", "big",
                "--manifest", str(self.kwargs["in_path"]),
                "--out", str(out_path),
                "--plans", "16", "--workers", "16"]
        if self.kwargs.get("motion"):
            argv.append("--motion")
        self.runner.start(argv, cwd=PACKING_DIR)

    def on_done(self):
        self.bar.stop()
        self.bar.config(mode="determinate", value=100)
        self.pct.set("100%")
        if self._out_path.exists():
            self.status.set("추론 완료 — '다음' 으로 적재 실행으로 이동")
            self.btn_next.config(state="normal")
        else:
            self.status.set("실패 — 출력 파일이 생성되지 않음")

    def _to_run(self):
        self.nav.go(ExecutionRunScreen, moves_path=self._out_path)


class ExecutionRunScreen(Screen):
    """적재 실행 — sim 뷰어 자동 띄움 + 로봇 동기화 (dual 모드)."""

    def build(self):
        self.root.title("실행 — 적재")
        self.header("적재 실행", back_to=WelcomeScreen)

        info = (ttk.LabelFrame(self.container, text="설정"))
        info.pack(fill="x", padx=10, pady=4)
        moves = self.kwargs.get("moves_path", DEFAULT_MOVES)
        ttk.Label(info, text=f"moves: {moves}").pack(anchor="w", padx=10, pady=4)
        ttk.Label(info, text="모드: 디지털 트윈 (sim + 실물 동기화)").pack(anchor="w", padx=10, pady=4)

        hw = (ttk.LabelFrame(self.container, text="하드웨어 포트"))
        hw.pack(fill="x", padx=10, pady=4)
        row = ttk.Frame(hw); row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text="Arduino port").pack(side="left")
        self.port = tk.StringVar(value="/dev/tty.usbmodem0001" if IS_MAC else "/dev/ttyACM0")
        ttk.Entry(row, textvariable=self.port, width=28).pack(side="left", padx=(4, 16))
        ttk.Label(row, text="CAN").pack(side="left")
        self.can = tk.StringVar(value="can0")
        ttk.Entry(row, textvariable=self.can, width=10).pack(side="left", padx=(4, 16))
        ttk.Label(row, text="Speed").pack(side="left")
        self.speed = tk.StringVar(value="1.0")
        ttk.Entry(row, textvariable=self.speed, width=6).pack(side="left", padx=(4, 0))

        btns = (ttk.Frame(self.container)); btns.pack(fill="x", padx=10, pady=8)
        ttk.Button(btns, text="▶ 적재 실행", width=20, command=self._run).pack(side="left", padx=4)
        ttk.Button(btns, text="■ Stop", width=10, command=self.runner.stop).pack(side="left", padx=4)

        self.make_log(height=18)
        self._moves = moves

    def _run(self):
        if self.runner.is_running():
            self.log_q.put(("note", "이전 작업 중지 후 새로 시작 ...\n"))
            self.runner.stop()
        release_link(self.log_q)
        py = python_cmd(need_viewer=True)
        argv = [py, "manager/main.py", "--mode", "dual",
                "--moves", str(self._moves),
                "--speed", self.speed.get(),
                "--port", self.port.get(),
                "--can", self.can.get()]
        ok = self.runner.start(argv)
        if ok:
            dock_launcher_and_viewer(self.root, self.log_q)


# ---------- 개발자 모드 ----------
class DeveloperMenuScreen(Screen):
    """개발자 모드 — 6 개 서브 메뉴."""

    def build(self):
        self.root.title("개발자 모드")
        self.header("개발자 모드", back_to=WelcomeScreen)

        grid = (ttk.Frame(self.container))
        grid.pack(expand=True, fill="both", padx=40, pady=20)

        items = [
            ("Algorithm Test",    AlgorithmDevScreen,  "입력 → 추론 → 완료 알림"),
            ("Arm",             ArmDevScreen,         "demo 녹화 + 함수 호출 테스트"),
            ("Suction",         SuctionDevScreen,     "ON / OFF 토글 테스트"),
            ("Camera",          CameraDevScreen,      "wrist + overview RGB 표시"),
            ("Rail",            RailDevScreen,        "INIT / MOVE / H / SPEED 직접 명령"),
            ("통합 제어",        IntegratedDevScreen,  "카메라 2 대 + 시뮬레이션 + arm / rail / suction 한 화면"),
        ]
        for i, (label, cls, desc) in enumerate(items):
            fr = ttk.Frame(grid); fr.pack(fill="x", pady=4)
            ttk.Button(fr, text=label, width=22,
                       command=lambda c=cls: self.nav.go(c)).pack(side="left")
            ttk.Label(fr, text=desc, foreground="#666").pack(side="left", padx=12)


class AlgorithmDevScreen(Screen):
    """알고리즘 개발 — 입력/출력 경로 + 추론 (완료 시 알림창)."""

    def build(self):
        self.root.title("개발자 — 알고리즘")
        self.header("알고리즘 개발", back_to=DeveloperMenuScreen)

        box = (ttk.LabelFrame(self.container, text="경로"))
        box.pack(fill="x", padx=10, pady=4)
        r1 = ttk.Frame(box); r1.pack(fill="x", padx=8, pady=6)
        ttk.Label(r1, text="입력:", width=8).pack(side="left")
        self.in_var = tk.StringVar(value=str(DEFAULT_INPUT))
        ttk.Entry(r1, textvariable=self.in_var).pack(side="left", fill="x", expand=True, padx=(4, 4))
        ttk.Button(r1, text="찾기…", command=self._pick_in, width=8).pack(side="left")
        r2 = ttk.Frame(box); r2.pack(fill="x", padx=8, pady=6)
        ttk.Label(r2, text="출력:", width=8).pack(side="left")
        self.out_var = tk.StringVar(value=str(DEFAULT_MOVES))
        ttk.Entry(r2, textvariable=self.out_var).pack(side="left", fill="x", expand=True, padx=(4, 4))

        opts = (ttk.Frame(self.container)); opts.pack(fill="x", padx=10, pady=4)
        self.skip = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="추론 스킵 (기존 출력 그대로)",
                        variable=self.skip).pack(side="left", padx=8)
        self.motion = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="--motion (Piper reach 검증)",
                        variable=self.motion).pack(side="left", padx=8)

        btns = (ttk.Frame(self.container)); btns.pack(fill="x", padx=10, pady=8)
        ttk.Button(btns, text="▶ 추론", width=12, command=self._run).pack(side="left", padx=4)
        ttk.Button(btns, text="■ Stop", width=10, command=self.runner.stop).pack(side="left", padx=4)

        self.make_log(height=16)

    def _pick_in(self):
        p = filedialog.askopenfilename(initialdir=str(SEQUENCE_DIR))
        if p: self.in_var.set(p)

    def _run(self):
        out_path = Path(self.out_var.get())
        if self.skip.get():
            if not out_path.exists():
                messagebox.showerror("출력 없음", f"스킵하려면 파일이 있어야: {out_path}")
                return
            self._notify_done(out_path)
            return
        in_path = Path(self.in_var.get())
        if not in_path.exists():
            messagebox.showerror("입력 없음", f"{in_path}")
            return
        self._pending_out = out_path
        argv = [sys.executable, "plan_moves.py", "--mode", "big",
                "--manifest", str(in_path), "--out", str(out_path),
                "--plans", "16", "--workers", "16"]
        if self.motion.get():
            argv.append("--motion")
        self.runner.start(argv, cwd=PACKING_DIR)

    def on_done(self):
        if hasattr(self, "_pending_out") and self._pending_out.exists():
            self._notify_done(self._pending_out)

    def _notify_done(self, out_path: Path):
        messagebox.showinfo("추론 완료", f"출력:\n{out_path}")


class ArmDevScreen(Screen):
    """arm — demo 녹화 + 함수 호출 테스트."""

    # 로그를 남기지 않고, 함수 호출이 오면 먼저 멈추는 배경 sim 작업
    BACKGROUND_JOBS = ("mirror", "preview")
    # 실물 reset: 팔이 움직이기 시작하면 subprocess 가 이 줄을 찍고, GUI 가 레일에 MOVE 0 을 보낸다
    RAIL_RESET_MARKER = "[reset] 팔 이동 시작 · 레일 MOVE 0"
    PLAY_PREFIX = "[PLAY] "   # manager/test_play.py PLAY_PREFIX 와 같게 유지 (레일·흡착 요청 줄)

    def build(self):
        self.root.title("개발자 — arm")
        self.header("arm", back_to=DeveloperMenuScreen)
        self._build_can_controls(self.container)
        self._build_arm_controls(self.container)

        output = ttk.Frame(self.container)
        output.pack(fill="both", expand=True)
        self._build_sim_panel(output)   # 첫 함수 호출 때 왼쪽에 pack 된다
        log_panel = ttk.Frame(output)
        log_panel.pack(side="right", fill="both", expand=True)
        self.make_log(parent=log_panel, height=14).configure(width=42)

    def _build_sim_panel(self, parent):
        self._sim_frames = None
        self._sim_after = None
        self.sim_panel = ttk.LabelFrame(parent, text="MuJoCo 시뮬레이션")
        self.sim_preview = ttk.Label(self.sim_panel, anchor="center")
        self.sim_preview.pack(fill="both", expand=True, padx=4, pady=4)

    def _build_arm_controls(self, parent):
        rec = (ttk.LabelFrame(parent, text="데모 녹화 (실물 Piper CAN)"))
        rec.pack(fill="x", padx=10, pady=4)
        r = ttk.Frame(rec); r.pack(fill="x", padx=8, pady=6)
        ttk.Label(r, text="name").pack(side="left")
        self.name = tk.StringVar(value="mv_pos")
        ttk.Combobox(r, textvariable=self.name, values=["mv_pos", "approach_to_buffer"],
                     width=20, state="readonly").pack(side="left", padx=(4, 16))
        ttk.Label(r, text="port (선택)").pack(side="left")
        self.arm_port = tk.StringVar(value="")
        ttk.Entry(r, textvariable=self.arm_port, width=24).pack(side="left", padx=(4, 16))
        ttk.Button(r, text="● 녹화 시작", command=self._record).pack(side="left")

        fn = (ttk.LabelFrame(parent, text="함수 호출 테스트"))
        fn.pack(fill="x", padx=10, pady=4)
        row = ttk.Frame(fn); row.pack(fill="x", padx=8, pady=(6, 0))
        row_b = ttk.Frame(fn); row_b.pack(fill="x", padx=8, pady=(0, 6))
        for parent_row, label, func in ((row, "reset", "reset"),
                                        (row, "mv_pos", "mv_pos"),
                                        (row, "approach_to_buffer", "approach_to_buffer"),
                                        (row, "packing", "packing"),
                                        (row_b, "▶ test play", "test_play"),
                                        (row_b, "alignment(pack)", "alignment_pack"),
                                        (row_b, "alignment(unpack)", "alignment_unpack")):
            ttk.Button(parent_row, text=label, width=18,
                       command=lambda f=func: self._call(f)).pack(side="left", padx=4, pady=2)
        ttk.Button(row_b, text="■ 중지", width=10,
                   command=self._stop_call).pack(side="left", padx=(12, 4), pady=2)

        # 실물 연동 체크 — 체크 해제 시 sim 만
        row2 = ttk.Frame(fn); row2.pack(fill="x", padx=8, pady=(0, 6))
        self.use_real_call = tk.BooleanVar(value=False)
        self._job_kind = None
        self._rail_reset_job = False
        self._play_rail = "idle"       # test play 레일 상태: idle / moving / done / 실패 이유
        self._play_wait = None         # GUI 답을 기다리는 요청: "rail" / "SUCTION ON" / "SUCTION OFF"
        self.use_real_call.trace_add("write", self._on_real_toggle)
        ttk.Checkbutton(row2,
                        text="실물 연동 (체크 해제 시 sim 만)",
                        variable=self.use_real_call).pack(side="left")
        # 팔 관절 속도 (deg/s) — 실물 mv_pos 는 그대로, sim/dual 동작은 follow 배율로 환산
        ttk.Label(row2, text="팔 속도 (deg/s)").pack(side="left", padx=(16, 4))
        self.arm_speed = tk.StringVar(value="30.0")
        ttk.Entry(row2, textvariable=self.arm_speed, width=6).pack(side="left")
        ttk.Label(row2, text=f"(0 < v ≤ {ARM_MAX_SPEED_DEG_S:g})").pack(side="left", padx=(4, 0))

    def _build_can_controls(self, parent):
        self._can_after = None
        self._can_activation = None
        self.can = tk.StringVar(value=self.nav.can_interface)
        self.can_status = tk.StringVar(value="연결 안 됨")

        frame = ttk.LabelFrame(parent, text="PiPER CAN 연결 (상태·관절 피드백)")
        frame.pack(fill="x", padx=10, pady=4)
        row = ttk.Frame(frame)
        row.pack(fill="x", padx=8, pady=6)
        ttk.Label(row, text="CAN 인터페이스").pack(side="left")
        ttk.Label(row, textvariable=self.can, width=10).pack(side="left", padx=(4, 12))
        self.can_connect = ttk.Button(row, text="연결", width=10, command=self._toggle_can)
        self.can_connect.pack(side="left")
        ttk.Button(row, text="모터 해제", width=10, command=self._release_motors).pack(side="left", padx=(6, 0))
        ttk.Label(row, textvariable=self.can_status).pack(side="left", padx=12)
        self._refresh_can_display()

    def _refresh_can_display(self):
        self._cancel_can_callback()
        self._can_has_feedback = None
        self._can_mode_report = None
        self._can_diagnosis = None
        self._can_connected_at = time.monotonic()
        self._poll_can_feedback()

    def _toggle_can(self):
        interface = self.can.get()
        link = self.nav.can_link
        if link.bus is not None or link.want_connected:
            self._cancel_can_callback()
            link.disconnect()
            self.nav.can_feedback.clear()
            self.can_connect.config(text="연결")
            self.can_status.set("연결 안 됨")
            self.log_q.put(("note", f"[{interface}] PiPER CAN 피드백 연결을 끊었습니다.\n"))
            return
        try:
            self._open_can(interface)
        except CanInterfaceDown:
            self._activate_can(interface)
        except (OSError, ImportError) as error:
            self._can_failed(error)

    def _stop_call(self):
        """실행 중인 함수 호출(sim/실물)을 중간에 멈춘다.

        SIGTERM → 스크립트 안에서 SystemExit 로 바뀌어 실물 이동 루프가 현재 자세 유지(hold) 후 종료.
        3 초 안에 안 끝나면 JobRunner 가 강제 kill.
        """
        if not self._busy():
            self.log_q.put(("warn", "중지할 동작이 없습니다."
                                    + (" (실물 미러링만 실행 중)" if self.runner.is_running() else "") + "\n"))
            return
        if (self._rail_reset_job or self._job_kind == "test_play") and LINK.connected:
            LINK.send("STOP")   # reset / test play 중 레일도 함께 정지 (흡착은 그대로 — 상자 낙하 방지)
        self.runner.stop()

    def on_output(self, text: str):
        if self._rail_reset_job and text.startswith(self.RAIL_RESET_MARKER) and self.runner.is_running():
            LINK.send("MOVE 0.000")
        if self._job_kind == "test_play" and self.runner.is_running():
            self._play_on_line(text.strip())

    # ---------- test play: subprocess 의 레일·흡착 요청을 아두이노 연결로 처리 ----------
    def _play_reply(self, ok: bool, reason: str = ""):
        self._play_wait = None
        self.runner.send_line("OK" if ok else f"FAIL {reason}")

    def _play_on_line(self, line: str):
        if line.startswith(self.PLAY_PREFIX):                 # subprocess 의 요청
            request = line[len(self.PLAY_PREFIX):].split()
            if request[0] == "RAIL_START":
                if LINK.send(f"MOVE {float(request[1]):.3f}"):
                    self._play_rail = "moving"
                    self._play_reply(True)
                else:
                    self._play_reply(False, "아두이노 연결 안 됨")
            elif request[0] == "RAIL_WAIT":
                if self._play_rail == "moving":
                    self._play_wait = "rail"                    # DONE 이 오면 답한다
                elif self._play_rail in ("idle", "done"):
                    self._play_reply(True)
                else:
                    self._play_reply(False, self._play_rail)
            elif request[0] == "SUCTION":
                if LINK.send(request[1]):
                    self._play_wait = f"SUCTION {request[1]}"  # "SUCTION ON/OFF" 응답이 오면 답한다
                else:
                    self._play_reply(False, "아두이노 연결 안 됨")
            return
        # 아두이노 응답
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

    def _release_motors(self):
        """휴식 자세(skills.POWER_OFF_DEG)로 이동한 뒤 6축 모터 힘을 푼다 (skills.power_off)."""
        if self._busy():
            self.log_q.put(("warn", "실행 중인 동작을 먼저 정지한 뒤 모터를 해제하세요.\n"))
            return
        if not messagebox.askyesno(
                "모터 해제",
                "PiPER 를 휴식 자세로 옮긴 뒤 6축 모터의 힘을 풉니다.\n"
                "이동 경로에 사람·물체가 없는지 확인하세요.\n"
                "(이동 중 오류가 나면 힘을 풀지 않고 그 자리에서 멈춥니다.)\n\n"
                "진행할까요?", icon="warning", default="no"):
            return
        self._call("power_off", force_real=True)

    def _activate_can(self, interface):
        pkexec, ip = shutil.which("pkexec"), shutil.which("ip")
        command = ["ip", "link", "set", interface, "up", "type", "can", "bitrate", "1000000"]
        if not pkexec or not ip:
            self._can_failed(f"터미널에서 {shlex.join(['sudo', *command])} 실행 후 다시 연결하세요.")
            return
        try:
            self._can_activation = subprocess.Popen(
                [pkexec, ip, *command[1:]], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except OSError as error:
            self._can_failed(error)
            return
        self.can_connect.config(state="disabled")
        self.can_status.set(f"{interface} 활성화 중 · 관리자 인증 대기")
        self._can_after = self.root.after(100, self._poll_can_activation, interface, command)

    def _poll_can_activation(self, interface, command):
        self._can_after = None
        process = self._can_activation
        if process.poll() is None:
            self._can_after = self.root.after(100, self._poll_can_activation, interface, command)
            return
        self._can_activation = None
        _, error = process.communicate()
        if process.returncode:
            reason = error.strip() or f"{interface} 활성화 실패 (코드 {process.returncode})"
            self._can_failed(f"{reason}\n터미널 명령 · {shlex.join(['sudo', *command])}")
            return
        try:
            self._open_can(interface)
        except (OSError, ImportError) as error:
            self._can_failed(error)

    def _open_can(self, interface):
        self.nav.can_link.connect(interface)
        self.can_connect.config(state="normal")
        self._refresh_can_display()

    def _poll_can_feedback(self):
        self._can_after = None
        interface = self.can.get()
        link = self.nav.can_link
        if link.bus is None and not link.want_connected:
            self.can_connect.config(text="연결")
            self.can_status.set("연결 안 됨")
            return
        self.can_connect.config(text="연결 끊기")   # 자동 재연결 대기 중에도 끊기로 멈출 수 있게
        received = self.nav.can_feedback
        ready = len(received) == len(FEEDBACK_IDS)
        diagnosis = link.diagnosis
        if link.bus is None:
            self.can_status.set(f"{interface} · 자동 재연결 대기" + (f" · {diagnosis}" if diagnosis else ""))
        elif ready and link.mode_ready:
            self.can_status.set(f"{interface} · PiPER 연결 완료 · CAN/MOVE_J")
        elif link.mode_pending:
            self.can_status.set(f"{interface} · CAN/MOVE_J 전환 대기 중")
        elif not ready and diagnosis:
            self.can_status.set(f"{interface} · {diagnosis}")
        elif link.mode_error:
            self.can_status.set(f"{interface} · CAN/MOVE_J 전환 실패 · 로그 확인")
        elif ready:
            self.can_status.set(f"{interface} · PiPER 피드백 수신 중 · CAN/MOVE_J 상태 확인")
        elif time.monotonic() - self._can_connected_at < 2:
            self.can_status.set(f"{interface} · 피드백 대기 중")
        else:
            self.can_status.set(f"{interface} · 피드백 {len(received)}/{len(FEEDBACK_IDS)} · 원인 확인 중")
        if diagnosis and diagnosis != self._can_diagnosis:
            self.log_q.put(("warn", f"[{interface}] 진단 · {diagnosis}\n"))
        self._can_diagnosis = diagnosis
        if ready and self._can_has_feedback is not True:
            self.log_q.put(("done", f"[{interface}] PiPER 연결 완료 (상태·관절 피드백 확인).\n"))
        elif not ready and self._can_has_feedback is True:
            self.log_q.put(("warn", f"[{interface}] PiPER 피드백이 끊겼습니다.\n"))
        self._can_has_feedback = ready
        if link.mode_ready:
            mode_report = ("done", f"[{interface}] CAN/MOVE_J 모드 확인.\n")
        elif link.mode_error:
            mode_report = ("err", f"[{interface}] {link.mode_error}\n")
        else:
            mode_report = None
        if mode_report is not None and mode_report != self._can_mode_report:
            self.log_q.put(mode_report)
        self._can_mode_report = mode_report
        self._can_after = self.root.after(100, self._poll_can_feedback)

    def _cancel_can_callback(self):
        if self._can_after is not None:
            self.root.after_cancel(self._can_after)
            self._can_after = None
        if self._can_activation is not None:
            self._can_activation.terminate()
            self._can_activation = None

    def _can_failed(self, error):
        self._cancel_can_callback()
        self.can_connect.config(text="연결", state="normal")
        self.can_status.set("CAN 연결 실패 · 로그 확인")
        self.log_q.put(("err", f"PiPER CAN 연결 실패 · {error}\n"))

    def destroy(self):
        self._cancel_can_callback()
        if self._sim_after is not None:
            self.root.after_cancel(self._sim_after)
        super().destroy()
        if self._sim_frames is not None:
            self._sim_frames.cleanup()

    def _record(self):
        cmd = [python_cmd(need_viewer=False), "manager/demos/record.py",
               "--name", self.name.get(), "--backend", "real",
               "--can", self.can.get()]
        if self.arm_port.get():
            release_link(self.log_q)
            cmd += ["--port", self.arm_port.get()]
        shell = f'cd {shlex.quote(str(ROOT))} && {shlex.join(cmd)}; echo; echo "[종료]"; read -n 1'
        if IS_MAC:
            subprocess.Popen(["osascript", "-e",
                              'on run argv\n  tell application "Terminal"\n    activate\n'
                              '    do script (item 1 of argv)\n  end tell\nend run', shell])
            self.log_q.put(("note", "새 Terminal 창에서 녹화 중.\n"))
        elif sys.platform.startswith("linux"):
            for term in ("gnome-terminal", "konsole", "xterm"):
                if shutil.which(term):
                    sep = "--" if term == "gnome-terminal" else "-e"
                    argv = [term, sep, "bash", "-c", shell]
                    subprocess.Popen(argv)
                    self.log_q.put(("note", f"{term} 새 창에서 녹화 중.\n"))
                    return
            self.log_q.put(("err", "터미널을 못 찾음.\n"))

    # ---------- 함수 호출 / 실물 미러링 ----------
    def _busy(self) -> bool:
        """미러링이 아닌 실제 작업(함수 호출·모터 해제)이 돌고 있는지."""
        return self.runner.is_running() and self._job_kind not in self.BACKGROUND_JOBS

    def _show_sim_pose(self):
        """시작 자세를 한 프레임 그려 시뮬레이션 패널을 채운다 (로그 없이 바로 종료)."""
        self._start_sim_job("preview", robot_init="pass", call="pass", mirror=False)

    def _stop_mirror(self):
        if self.runner.is_running() and self._job_kind in self.BACKGROUND_JOBS:
            self.runner.stop(quiet=True)

    def _on_real_toggle(self, *_):
        if self.use_real_call.get():
            if not self.runner.is_running():
                self._start_mirror()
        else:
            self._stop_mirror()

    def _start_mirror(self):
        """실물 연동 중 대기 상태: 하드웨어 관절각을 계속 읽어 시뮬 화면에 반영."""
        self._start_sim_job("mirror", robot_init="pass", call="while True: on_step(); time.sleep(.05)",
                            mirror=True)

    def _call(self, func: str, force_real: bool = False):
        """선택한 동작을 한 번 실행하고 시뮬레이션 화면에 표시."""
        if self._busy():
            self.log_q.put(("warn", "함수 호출 테스트가 실행 중입니다.\n"))
            return
        use_real = force_real or self.use_real_call.get()
        try:
            speed_deg_s = float(self.arm_speed.get())
        except ValueError:
            speed_deg_s = math.nan
        if not (0 < speed_deg_s <= ARM_MAX_SPEED_DEG_S):
            self.log_q.put(("err", f"팔 속도는 0 초과 {ARM_MAX_SPEED_DEG_S:g} deg/s 이하 숫자여야 합니다: "
                                   f"{self.arm_speed.get()!r}\n"))
            return
        # Robot.follow 는 speed=1 일 때 0.02 s 마다 최대 0.03 rad (≈86 deg/s) 진행
        follow_speed = speed_deg_s / math.degrees(0.03 / 0.02)
        real_skills = ("reset", "mv_pos", "approach_to_buffer", "packing", "power_off")   # PiperArm 으로 실물 구동되는 동작
        if use_real and func in real_skills and self.nav.can_link.mode_pending:
            self.log_q.put(("warn", f"CAN/MOVE_J 전환 결과를 확인한 뒤 {func}를 실행하세요.\n"))
            return
        if use_real and func in ("reset", "test_play") and not LINK.connected:
            self.log_q.put(("err", f"실물 {func} 은 레일·흡착도 함께 움직입니다 · 아두이노를 먼저 연결하세요 "
                                   "(통합 제어 / Rail 화면의 '아두이노 연결').\n"))
            return
        if use_real and func == "test_play" and self.nav.can_link.mode_pending:
            self.log_q.put(("warn", "CAN/MOVE_J 전환 결과를 확인한 뒤 test play 를 실행하세요.\n"))
            return
        self._stop_mirror()
        self._rail_reset_job = use_real and func == "reset"
        if func == "test_play":
            self._play_rail, self._play_wait = "idle", None
            if use_real:
                robot_init = (
                    "import test_play\n"
                    "    def show_joints(q_deg):\n"
                    "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                    "        on_step()\n"
                    "    def show_rail(mm):\n"
                    "        s.d.qpos[0] = mm / 1000.0\n"
                    "        on_step(force=True)"
                )
                call = (f"test_play.run_real({self.can.get().strip()!r}, on_feedback=show_joints, "
                        f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail)")
            else:
                robot_init = "import test_play\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
                call = f"test_play.run_sim(robot, speed={follow_speed!r})"
            self._start_sim_job(func, robot_init, call, mirror=use_real, stdin=use_real)
            return
        if "alignment" in func:
            call = f'skills.alignment(robot, "{func.split("_")[1]}")'
        else:
            call = f"skills.{func}(robot, speed={follow_speed!r})"
        if use_real and func in real_skills:
            # 시뮬 화면은 on_step 안의 미러가 실물 관절각으로 맞춘다
            robot_init = (
                "from arm import run_real_skill, power_off_arm\n"
                "    rail_request = [" + repr(self._rail_reset_job) + "]\n"
                "    def show_joints(q_deg):\n"
                "        if rail_request[0]:   # 첫 피드백 = 팔 이동 루프 시작 → GUI 가 레일 MOVE 0 전송\n"
                "            rail_request[0] = False\n"
                f"            print({self.RAIL_RESET_MARKER!r}, flush=True)\n"
                "        s.d.qpos[1:7] = np.radians(q_deg)   # 이동 루프 실측값 (미러가 최신이면 덮어씀)\n"
                "        on_step()"
            )
            channel = self.can.get().strip()
            if func == "power_off":
                call = f"power_off_arm({channel!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r})"
            else:
                call = (f"run_real_skill({channel!r}, {func!r}, on_feedback=show_joints, "
                        f"speed_deg_s={speed_deg_s!r})")
        elif use_real:
            release_link(self.log_q)
            port = self.arm_port.get() or "/dev/ttyACM0"
            robot_init = (
                f"robot = Robot.dual(s.m, s.d, "
                f"arduino_port={port!r}, can={self.can.get()!r}, on_step=on_step)"
            )
        else:
            robot_init = "robot = Robot.sim(s.m, s.d, on_step=on_step)"
        self._start_sim_job(func, robot_init, call, mirror=use_real)

    def _start_sim_job(self, kind, robot_init, call, mirror, stdin=False):
        """MuJoCo 화면을 그리는 subprocess 실행.

        mirror=True 면 CAN 관절 피드백(수신 전용)을 계속 읽어, 그릴 때마다 시뮬 팔 관절을
        실물 각도로 맞춘다 (명령값이 아니라 하드웨어 실측값을 보여줌). 레일은 시뮬 값 그대로.
        """
        if self._sim_after is not None:
            self.root.after_cancel(self._sim_after)
            self._sim_after = None
        if self._sim_frames is None:
            self._sim_frames = tempfile.TemporaryDirectory(prefix="manibox-arm-")
        frame_path = Path(self._sim_frames.name) / "frame.ppm"
        script_path = Path(self._sim_frames.name) / f"{kind}.py"
        if kind != "mirror":
            frame_path.unlink(missing_ok=True)
            self.sim_preview.configure(image="", text="시뮬레이션 준비 중…")
        if not self.sim_panel.winfo_manager():   # Arm 화면은 첫 호출 때 표시, 통합 화면은 이미 배치됨
            self.sim_panel.pack(side="left", fill="both", padx=(10, 0), pady=10)
        mirror_init = (f"from arm import JointMirror\nmirror = JointMirror({self.can.get().strip()!r})\n"
                       if mirror else "mirror = None\n")
        quiet = kind in self.BACKGROUND_JOBS
        on_stop = ("        raise\n" if quiet else
                   "        print('[중지됨] 사용자 중지 — 현재 자세 유지')\n"
                   "        raise\n")
        on_ok = "" if quiet else "        print('OK')\n"
        script = (
            "import signal, sys, time\n"
            "from pathlib import Path\n"
            "def cancel_motion(signum, frame):\n"
            "    raise SystemExit(130)\n"
            "signal.signal(signal.SIGTERM, cancel_motion)\n"
            "sys.path.insert(0, 'modules/arm')\n"
            "sys.path.insert(0, 'manager')\n"
            "import mujoco\n"
            "import numpy as np\n"
            "from stacking import Stacker, READY, set_view\n"
            "from robot import Robot\n"
            "import skills\n"
            + mirror_init +
            "s = Stacker([1])\n"
            "s.q = READY.copy(); s.d.qpos[:] = s.q\n"
            "mujoco.mj_forward(s.m, s.d)\n"
            f"frame = Path({str(frame_path)!r})\n"
            "pending = frame.with_suffix('.tmp')\n"
            "cam = mujoco.MjvCamera()\n"
            "set_view(cam)\n"
            "last_frame = 0.0\n"
            "mirror_live = None\n"
            "with mujoco.Renderer(s.m, height=300, width=480) as renderer:\n"
            "    def on_step(force=False):\n"
            "        global last_frame, mirror_live\n"
            "        now = time.monotonic()\n"
            "        if not force and now - last_frame < 1 / 20:\n"
            "            mujoco.mj_forward(s.m, s.d)\n"
            "            return\n"
            "        last_frame = now\n"
            "        if mirror is not None:\n"
            "            q = mirror.latest()\n"
            "            if q is not None:\n"
            "                s.d.qpos[1:7] = np.radians(q)\n"
            "            if (q is not None) != mirror_live:\n"
            "                mirror_live = q is not None\n"
            "                print('[실물 미러] 관절 피드백 수신 · 시뮬에 실물 각도 반영' if mirror_live\n"
            "                      else '[실물 미러] 관절 피드백 없음 · 시뮬 화면 멈춤', flush=True)\n"
            "        mujoco.mj_forward(s.m, s.d)\n"
            "        renderer.update_scene(s.d, camera=cam)\n"
            "        pixels = renderer.render()\n"
            "        pending.write_bytes(b'P6\\n480 300\\n255\\n' + pixels.tobytes())\n"
            "        pending.replace(frame)\n"
            "    on_step(force=True)\n"
            f"    {robot_init}\n"
            "    try:\n"
            f"        {call}\n"
            + on_ok +
            "    except SystemExit:\n"
            + on_stop +
            "    except Exception as e:\n"
            "        print('[예외]', type(e).__name__, e)\n"
            "    finally:\n"
            "        on_step(force=True)\n"
        )
        script_path.write_text(script)
        self._sim_frame_mtime = None
        self._sim_image = None
        self._job_kind = kind
        if self.runner.start([python_cmd(need_viewer=False), str(script_path)], quiet=quiet, stdin=stdin):
            self._poll_sim_frame(frame_path)
        elif kind != "mirror":
            self.sim_preview.configure(text="시뮬레이션 실행 실패 · 로그 확인")

    def _poll_sim_frame(self, frame_path):
        self._sim_after = None
        running = self.runner.is_running()
        try:
            mtime = frame_path.stat().st_mtime_ns
        except FileNotFoundError:
            if not running:
                self.sim_preview.configure(text="시뮬레이션 화면 생성 실패 · 로그 확인")
        else:
            if mtime != self._sim_frame_mtime:
                try:
                    self._sim_image = tk.PhotoImage(file=str(frame_path), format="PPM")
                    self.sim_preview.configure(image=self._sim_image, text="")
                    self._sim_frame_mtime = mtime
                except tk.TclError:
                    pass   # 교체 중인 프레임 — 다음 주기에 다시 읽음
        if running:
            self._sim_after = self.root.after(50, self._poll_sim_frame, frame_path)
            return
        if self._job_kind == "keyboard" and hasattr(self, "_keyboard_job_ended"):
            self._keyboard_job_ended()
        if self._job_kind != "mirror" and self.use_real_call.get():
            # 함수 호출이 끝나면 실물 미러링으로 복귀
            self._start_mirror()


class SuctionDevScreen(Screen):
    """suction 개발 — ON/OFF. Rail 화면과 같은 시리얼 연결(LINK) 을 쓴다.
    grip() / un_grip() 은 RealSuction 에서 on() / off() 와 같은 "ON" / "OFF" 전송이라 따로 두지 않는다."""

    def build(self):
        self.root.title("개발자 — suction")
        self.header("suction 테스트", back_to=DeveloperMenuScreen)
        self.make_conn_bar()
        self._build_suction_controls(self.container)
        self.make_log(height=12)

    def _build_suction_controls(self, parent):
        btns = (ttk.LabelFrame(parent, text="흡착 그리퍼"))
        btns.pack(fill="x", padx=10, pady=4)
        row = ttk.Frame(btns); row.pack(fill="x", padx=8, pady=10)
        ttk.Button(row, text="ON  (grip)", width=14,
                   command=lambda: LINK.send("ON")).pack(side="left", padx=8)
        ttk.Button(row, text="OFF  (un_grip)", width=14,
                   command=lambda: LINK.send("OFF")).pack(side="left", padx=8)
        ttk.Button(row, text="STATUS", width=10,
                   command=lambda: LINK.send("STATUS")).pack(side="left", padx=8)


class CameraDevScreen(Screen):
    """Camera 개발 — 현재 화면에서 wrist + overview 영상 미리보기."""

    def build(self):
        self.root.title("개발자 — camera")
        self.header("Camera modules (기본: wrist + overview)", back_to=DeveloperMenuScreen)

        info = (ttk.LabelFrame(self.container, text="설정"))
        info.pack(fill="x", padx=10, pady=4)
        self._build_camera_settings(info)
        ttk.Label(self.container, text="역할별 카메라를 고르세요 (번호가 바뀌어도 같은 카메라를 찾습니다). 안 쓰는 카메라는 '(사용 안 함)'.",
                  foreground="#555").pack(anchor="w", padx=14, pady=4)

        preview = ttk.Frame(self.container)
        preview.pack(fill="both", expand=True, padx=10, pady=4)
        self._build_camera_previews(preview)

        log_area = ttk.Frame(self.container)
        log_area.pack(fill="x")
        self.make_log(parent=log_area, height=5)

    def _build_camera_settings(self, parent):
        self._preview_after = None
        self._preview_stop = threading.Event()
        self._preview_workers = {}
        self._preview_labels = {}
        r = ttk.Frame(parent); r.pack(fill="x", padx=8, pady=6)
        # 카메라 선택: /dev/videoN 번호 대신 장치 이름으로 고른다 (USB 리셋 후 번호가 바뀌어도 유지)
        self._camera_combos = {}
        for role in ("wrist", "overview"):
            ttk.Label(r, text=role).pack(side="left")
            combo = ttk.Combobox(r, state="readonly", width=22)
            combo.pack(side="left", padx=(4, 12))
            combo.bind("<<ComboboxSelected>>", lambda _e, role=role: self._camera_selected(role))
            self._camera_combos[role] = combo
        refresh = ttk.Button(r, text="↻", width=3, command=self._refresh_camera_choices)
        refresh.pack(side="left", padx=(0, 12))
        self._preview_entries = (*self._camera_combos.values(), refresh)
        self._refresh_camera_choices()
        self._preview_start_button = ttk.Button(r, text="▶ RGB display", command=self._run)
        self._preview_start_button.pack(side="left", padx=4)
        self._preview_stop_button = ttk.Button(r, text="■ Stop", command=self._stop_preview,
                                              state="disabled")
        self._preview_stop_button.pack(side="left", padx=4)
        # ArUco 인식 표시 — 미리보기 중에도 켜고 끌 수 있다 (캡처 스레드는 self._aruco_enabled 만 읽음)
        self._aruco_var = tk.BooleanVar(master=self.root, value=True)
        self._aruco_enabled = True
        self._aruco_var.trace_add("write", lambda *_: setattr(self, "_aruco_enabled", bool(self._aruco_var.get())))
        ttk.Checkbutton(r, text="ArUco 인식", variable=self._aruco_var).pack(side="left", padx=(12, 4))

    UNUSED_CAMERA = "(사용 안 함)"

    def _refresh_camera_choices(self):
        """지금 연결된 카메라로 콤보박스 목록을 다시 만든다. 저장된 선택이 안 보이면 '(연결 안 됨)' 으로 표시."""
        cams = camdev.list_cameras()
        self._camera_choice_keys = {self.UNUSED_CAMERA: ""}
        for cam in cams:
            self._camera_choice_keys[f"{cam.label} · video{cam.index}"] = cam.key
        for role, combo in self._camera_combos.items():
            key = self.nav.camera_devices[role].get()
            dev = camdev.resolve(key, cams)
            if dev is not None and dev.key != key:   # 예전 방식 번호, 시리얼이 달라진 키 → 지금 키로 맞춘다
                key = dev.key
                self.nav.camera_devices[role].set(key)
            choices = dict(self._camera_choice_keys)
            shown = next((text for text, k in choices.items() if k == key), None)
            if shown is None:   # 저장된 카메라가 지금 없음 — 선택은 지우지 않고 그대로 둔다
                shown = f"(연결 안 됨) {key.split('|')[0]}"
                choices[shown] = key
            combo.configure(values=list(choices))
            combo.set(shown)
            combo._keys = choices

    def _camera_selected(self, role):
        combo = self._camera_combos[role]
        self.nav.camera_devices[role].set(combo._keys.get(combo.get(), ""))

    def _build_camera_previews(self, preview):
        """wrist / overview 패널을 preview 프레임 안에 좌우로 grid 배치."""
        preview.rowconfigure(0, weight=1)
        for column, role in enumerate(("wrist", "overview")):
            preview.columnconfigure(column, weight=1, uniform="camera")
            panel = ttk.LabelFrame(preview, text=role)
            panel.grid(row=0, column=column, sticky="nsew", padx=4)
            label = ttk.Label(panel, text="대기 중")
            label.place(relx=0.5, rely=0.5, anchor="center")
            self._preview_labels[role] = label

    def _run(self):
        if self._preview_workers:
            return
        keys = {role: var.get() for role, var in self.nav.camera_devices.items()}
        devices = {role: key for role, key in keys.items() if key}
        if not devices:
            self.log_q.put(("err", "카메라를 하나 이상 고르세요.\n"))
            return
        if len(set(devices.values())) != len(devices):
            self.log_q.put(("err", "wrist와 overview에는 서로 다른 카메라를 고르세요.\n"))
            return
        try:
            import cv2
            from PIL import Image, ImageTk
        except ImportError as error:
            self.log_q.put(("err", f"카메라 미리보기 모듈을 불러올 수 없습니다: {error}\n"))
            return
        for role, key in keys.items():   # 다음 실행 때도 같은 카메라
            try:
                camdev.save_key(role, key)
            except OSError as error:
                self.log_q.put(("warn", f"카메라 선택 저장 실패: {error}\n"))

        self._preview_stop.clear()
        self._preview_start_button.config(state="disabled")
        self._preview_stop_button.config(state="normal")
        for entry in self._preview_entries:
            entry.config(state="disabled")
        self._preview_titles = {}
        for role, label in self._preview_labels.items():
            label.master.config(text=role)
            label.config(image="", text="연결 중…" if role in devices else "미사용")
            label.image = None
        for role, key in devices.items():
            latest = deque(maxlen=1)
            worker = threading.Thread(target=self._capture_preview,
                                      args=(cv2, role, key, latest), daemon=True)
            self._preview_workers[role] = (worker, latest)
            worker.start()
        self._refresh_preview(Image, ImageTk)

    def _capture_preview(self, cv2, role, key, latest):
        """장치 키로 카메라를 찾아 연다. 끊기면 (USB 허브 리셋 등) 놓아 주고, 다시 나타나면 자동 재연결."""
        stop = self._preview_stop
        try:   # modules/camera/preview.py — 검출 + 거리 + CF 좌표 (설정: modules/camera/camera_config.json)
            sys.path.insert(0, str(ROOT / "modules" / "camera"))
            from preview import PreviewAnnotator
            annotator = PreviewAnnotator(role)
        except Exception as error:   # 설정 파일 오류 등 — 미리보기는 계속
            annotator = None
            self.log_q.put(("warn", f"{role}: ArUco 표시를 켤 수 없어 영상만 표시합니다 · {error}\n"))
        name = key.split("|")[0]
        capture, lost = None, False   # lost: 끊김을 이미 알렸는지 (같은 경고 반복 방지)
        try:
            while not stop.is_set():
                dev = camdev.resolve(key)
                if dev is not None:
                    capture = cv2.VideoCapture(dev.index, cv2.CAP_V4L2)
                    if not capture.isOpened():
                        capture.release()
                        capture = None
                if capture is None:
                    if not lost:
                        self.log_q.put(("err", f"{role} ({name}): 영상 장치를 열 수 없습니다. "
                                               "연결되면 자동으로 다시 엽니다.\n"))
                        latest.append("장치 없음 · 연결 대기 중…")
                        lost = True
                    stop.wait(1.0)
                    continue
                self._preview_titles[role] = f"{role} · {dev.label} · {dev.node}"
                opened_at, reconnected = time.monotonic(), lost
                if lost:
                    self.log_q.put(("note", f"{role}: {dev.label} 다시 연결됨 ({dev.node})\n"))
                    lost = False
                logged_ids, pending_ids, pending_n = None, None, 0
                missed = 0
                while not stop.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        missed += 1
                        if missed >= 5:
                            break
                        stop.wait(0.1)
                        continue
                    missed = 0
                    if annotator is not None and self._aruco_enabled:
                        markers = annotator.annotate(frame)
                        while annotator.notes:
                            self.log_q.put(("warn", f"[{annotator.notes.pop(0)}]\n"))
                        # 인식된 ID 목록이 바뀌어 5 프레임 유지될 때만 로그 (깜빡임으로 로그가 넘치지 않게)
                        ids = sorted(m["id"] for m in markers)
                        pending_n = pending_n + 1 if ids == pending_ids else 1
                        pending_ids = ids
                        if pending_n == 5 and ids != logged_ids:
                            text = ", ".join(f"ID{m['id']} {m['dist_m']:.2f}m {m['frame']}("
                                             + ", ".join(f"{v:+.3f}" for v in m["xyz"]) + ")"
                                             for m in sorted(markers, key=lambda m: m["id"]))
                            self.log_q.put(("note", f"[{role}] ArUco {text or '없음'}\n"))
                            logged_ids = ids
                    else:
                        logged_ids, pending_ids, pending_n = None, None, 0
                    latest.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                capture.release()   # 끊긴 장치를 바로 놓아야 OpenCV/V4L2 오류가 반복되지 않는다
                capture = None
                if not stop.is_set() and reconnected and time.monotonic() - opened_at < 15:
                    # 다시 열자마자 또 끊김 = 스트림을 여는 것 자체가 USB 리셋을 일으키는 상황.
                    # 계속 재시도하면 같은 허브의 Arduino·CAN 까지 3초마다 끊기므로 여기서 멈춘다.
                    latest.append("영상 중단 · USB 연결 확인")
                    self.log_q.put(("err", f"{role} ({dev.label}): 다시 연결한 직후 또 끊겨 재연결을 중단합니다. "
                                           "카메라를 PC USB 포트에 직접 꽂은 뒤 Stop → ▶ 로 다시 시작하세요.\n"))
                    return
                if not stop.is_set():
                    self.log_q.put(("warn", f"{role} ({dev.node}): 영상이 끊겼습니다 (USB 연결·대역폭 확인). "
                                            "다시 연결을 시도합니다.\n"))
                    latest.append("연결 끊김 · 재연결 중…")
                    lost = True
                    stop.wait(1.0)
        except cv2.error as error:
            if not stop.is_set():
                latest.append("영상 없음 · 로그 확인")
                self.log_q.put(("err", f"{role} ({name}): {error}\n"))
        finally:
            if capture is not None:
                capture.release()

    def _refresh_preview(self, Image, ImageTk):
        self._preview_after = None
        workers_active = any(worker.is_alive() for worker, _ in self._preview_workers.values())
        if not self._preview_stop.is_set():
            for role, (_, latest) in self._preview_workers.items():
                label = self._preview_labels[role]
                title = self._preview_titles.get(role)
                if title and label.master.cget("text") != title:
                    label.master.config(text=title)
                width = label.master.winfo_width() - 12
                height = label.master.winfo_height() - 30
                if width <= 0 or height <= 0:
                    continue
                try:
                    frame = latest.popleft()
                except IndexError:
                    continue
                if isinstance(frame, str):
                    self.nav.camera_frames.pop(role, None)
                    label.config(image="", text=frame)
                    label.image = None
                else:
                    self.nav.camera_frames[role] = time.monotonic()
                    image = Image.fromarray(frame)
                    scale = min(width / image.width, height / image.height)   # 작은 영상도 패널에 맞게 키운다
                    image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
                    label.image = ImageTk.PhotoImage(image, master=label)
                    label.config(image=label.image, text="")

        if workers_active:
            self._preview_after = self.root.after(33, self._refresh_preview, Image, ImageTk)
        else:
            self._preview_workers.clear()
            self._preview_start_button.config(state="normal")
            self._preview_stop_button.config(state="disabled")
            for entry in self._preview_entries:
                entry.config(state="readonly" if isinstance(entry, ttk.Combobox) else "normal")

    def _stop_preview(self):
        self._preview_stop.set()
        self.nav.camera_frames.clear()
        self._preview_stop_button.config(state="disabled")
        for role, label in self._preview_labels.items():
            label.master.config(text=role)
            label.config(image="", text="대기 중")
            label.image = None

    def destroy(self):
        self._preview_stop.set()
        self.nav.camera_frames.clear()
        if self._preview_after is not None:
            self.root.after_cancel(self._preview_after)
        super().destroy()


class RailDevScreen(Screen):
    """rail 개발 — 아두이노에 직접 INIT / MOVE / H / SPEED / ACCEL. 연결은 LINK (Suction 화면과 공유)."""

    SPEED_MAX_MM_S = 400.0      # 펌웨어: SPEED * stepsPerMM(2000/150) <= MAX_SPEED(5400)
    ACCEL_MAX_MM_S2 = 1500.0    # 펌웨어: ACCEL * stepsPerMM <= MAX_ACCEL(20000)

    def build(self):
        self.root.title("개발자 — rail")
        self.header("rail 테스트", back_to=DeveloperMenuScreen)
        self.make_conn_bar()
        self._build_rail_controls(self.container)

        tests = (ttk.LabelFrame(self.container, text="테스트 (test.py rail 전체)"))
        tests.pack(fill="x", padx=10, pady=4)
        row = ttk.Frame(tests); row.pack(fill="x", padx=8, pady=6)
        ttk.Button(row, text="전체 테스트 (test.py rail)", width=24,
                   command=self._full).pack(side="left", padx=4)
        ttk.Button(row, text="■ Stop", width=10,
                   command=self.runner.stop).pack(side="left", padx=4)
        ttk.Label(row, text="※ 실행 시 GUI 연결 자동 해제", foreground="#666").pack(side="left", padx=8)

        self.make_log(height=12)

    def _build_rail_controls(self, parent):
        ctl = (ttk.LabelFrame(parent, text="Rail"))
        ctl.pack(fill="x", padx=10, pady=4)

        r1 = ttk.Frame(ctl); r1.pack(fill="x", padx=8, pady=6)
        ttk.Button(r1, text="Initialize", width=20,
                   command=lambda: self._send("INIT")).pack(side="left", padx=4)
        ttk.Button(r1, text="Home", width=14,
                   command=lambda: self._send("H")).pack(side="left", padx=4)
        ttk.Button(r1, text="■ STOP", width=10,
                   command=lambda: self._send("STOP")).pack(side="left", padx=4)
        ttk.Button(r1, text="POS", width=8,
                   command=lambda: self._send("POS")).pack(side="left", padx=4)

        r2 = ttk.Frame(ctl); r2.pack(fill="x", padx=8, pady=6)
        ttk.Label(r2, text="MOVE (mm, 0~1000)").pack(side="left")
        self.move_mm = tk.StringVar(value="100")
        e_move = ttk.Entry(r2, textvariable=self.move_mm, width=10)
        e_move.pack(side="left", padx=(4, 4))
        e_move.bind("<Return>", lambda _e: self._move())
        ttk.Button(r2, text="MOVE", width=10, command=self._move).pack(side="left", padx=(0, 24))

        ttk.Label(r2, text=f"SPEED (mm/s, ~{self.SPEED_MAX_MM_S:.0f})").pack(side="left")
        self.speed_mm = tk.StringVar(value="300")
        e_speed = ttk.Entry(r2, textvariable=self.speed_mm, width=10)
        e_speed.pack(side="left", padx=(4, 4))
        e_speed.bind("<Return>", lambda _e: self._speed())
        ttk.Button(r2, text="SPEED 설정", width=12, command=self._speed).pack(side="left")

        r3 = ttk.Frame(ctl); r3.pack(fill="x", padx=8, pady=6)
        ttk.Label(r3, text=f"ACCEL (mm/s², ~{self.ACCEL_MAX_MM_S2:.0f})").pack(side="left")
        self.accel_mm = tk.StringVar(value="200")
        e_accel = ttk.Entry(r3, textvariable=self.accel_mm, width=10)
        e_accel.pack(side="left", padx=(4, 4))
        e_accel.bind("<Return>", lambda _e: self._accel())
        ttk.Button(r3, text="ACCEL 설정", width=12, command=self._accel).pack(side="left")

        r4 = ttk.Frame(ctl)
        r4.pack(fill="x", padx=8, pady=6)
        ttk.Button(r4, text="노브 수동", command=lambda: self._send("MODE MANUAL")).pack(side="left", padx=4)
        ttk.Button(r4, text="시리얼 제어", command=lambda: self._send("MODE SERIAL")).pack(side="left", padx=4)
        ttk.Button(r4, text="노브 값", command=lambda: self._send("KNOB")).pack(side="left", padx=4)
        ttk.Button(r4, text="상태", command=lambda: self._send("STATUS")).pack(side="left", padx=4)
        ttk.Label(r4, text="실측 위치 (mm)").pack(side="left", padx=(20, 4))
        self.measured_mm = tk.StringVar()
        e_measure = ttk.Entry(r4, textvariable=self.measured_mm, width=10)
        e_measure.pack(side="left", padx=4)
        e_measure.bind("<Return>", lambda _e: self._measure())
        ttk.Button(r4, text="적용", command=self._measure).pack(side="left", padx=4)

    # ---------- 명령 ----------
    def _send(self, cmd: str):
        LINK.send(cmd)

    @staticmethod
    def _parse(text: str):
        try:
            return float(text)
        except ValueError:
            return None

    def _move(self):
        mm = self._parse(self.move_mm.get())
        if mm is None or not (0.0 <= mm <= 1000.0):
            self.log_q.put(("err", f"MOVE 값은 0 ~ 1000 mm: {self.move_mm.get()!r}\n"))
            return
        self._send(f"MOVE {mm:.3f}")

    def _measure(self):
        mm = self._parse(self.measured_mm.get())
        if mm is None or not (0.0 <= mm <= 1000.0):
            self.log_q.put(("err", "실측 위치는 0~1000 mm로 입력하세요.\n"))
            return
        self._send(f"MEASURE {mm:.3f}")

    def _speed(self):
        v = self._parse(self.speed_mm.get())
        if v is None or not (0.0 < v <= self.SPEED_MAX_MM_S):
            self.log_q.put(("err", f"SPEED 값은 0 < v <= {self.SPEED_MAX_MM_S:.0f} mm/s: "
                                   f"{self.speed_mm.get()!r}\n"))
            return
        self._send(f"SPEED {v:g}")

    def _accel(self):
        v = self._parse(self.accel_mm.get())
        if v is None or not (0.0 < v <= self.ACCEL_MAX_MM_S2):
            self.log_q.put(("err", f"ACCEL 값은 0 < v <= {self.ACCEL_MAX_MM_S2:.0f} mm/s²: "
                                   f"{self.accel_mm.get()!r}\n"))
            return
        self._send(f"ACCEL {v:g}")

    def _full(self):
        release_link(self.log_q)
        self._refresh_conn()
        argv = [sys.executable, "test.py", "rail", "--port", self.port.get()]
        self.runner.start(argv)


class IntegratedDevScreen(ArmDevScreen, CameraDevScreen, RailDevScreen, SuctionDevScreen):
    """통합 제어 — 카메라 2 대(왼쪽 위) + MuJoCo 시뮬(오른쪽 위) + arm/rail/suction 제어(아래).

    각 개발 화면의 섹션 빌더와 동작 메서드를 그대로 물려받아 한 창에 배치한다.
    destroy 는 MRO 로 Arm(CAN 콜백·sim) → Camera(미리보기) → Screen 순서로 모두 정리된다.
    """

    def build(self):
        self._saved_geometry = (self.root.geometry(), self.root.minsize())
        self.root.minsize(1400, 900)
        if self.root.winfo_width() < 1400 or self.root.winfo_height() < 900:
            self.root.geometry("1600x1000")
        self.root.title("개발자 — 통합 제어")
        self.header("통합 제어", back_to=DeveloperMenuScreen)

        body = ttk.Frame(self.container)
        body.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        body.columnconfigure(0, weight=1, uniform="top")
        body.columnconfigure(1, weight=1, uniform="top")
        body.rowconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)

        # ---- 왼쪽 위: 카메라 2 대 ----
        cams = ttk.LabelFrame(body, text="카메라 (wrist · overview)")
        cams.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._build_camera_settings(cams)
        previews = ttk.Frame(cams)
        previews.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        self._build_camera_previews(previews)

        # ---- 오른쪽 위: 시뮬레이션 ----
        self._build_sim_panel(body)
        self.sim_panel.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self.sim_preview.configure(text="시뮬레이션 준비 중…")

        # ---- 아래: 연결 + 제어 탭 | 로그 ----
        bottom = ttk.Frame(body)
        bottom.grid(row=1, column=0, columnspan=2, sticky="nsew")
        bottom.rowconfigure(0, weight=1)
        bottom.columnconfigure(0, weight=3)
        bottom.columnconfigure(1, weight=2)

        controls = ttk.Frame(bottom)
        controls.grid(row=0, column=0, sticky="nsew")
        conn = ttk.Frame(controls)
        conn.pack(fill="x")
        self.make_conn_bar(conn)
        self._build_can_controls(conn)

        tabs = ttk.Notebook(controls)
        tabs.pack(fill="both", expand=True, padx=10, pady=4)
        for title, builder in (("Arm", self._build_arm_controls),
                               ("Rail", self._build_rail_controls),
                               ("Suction", self._build_suction_controls),
                               ("Keyboard", self._build_keyboard_controls)):
            page = ttk.Frame(tabs)
            tabs.add(page, text=title)
            builder(page)

        log_panel = ttk.Frame(bottom)
        log_panel.grid(row=0, column=1, sticky="nsew")
        self.make_log(parent=log_panel, height=8).configure(width=40)

        self._show_sim_pose()

    # ---------- 키보드 모드 ----------
    KB_STEPS_DEG = (0.1, 0.5, 1.0, 2.0, 5.0)
    KB_HELP = ("1~6 관절 선택 · ←/→ 선택 관절 감소/증가 (움직이는 중 반대 키 = 정지) · [ / ] step 감소/증가 · "
               "0 모든 관절 0° · ↑/↓ 레일 +/− (Ctrl+↑/↓ 는 작은 step, 이동 중 반대 키 = 정지, INIT 불필요) · "
               "p 레일 목표 위치로 · o 레일 원점(0 mm)으로 한 번에 이동 · q 흡착 ON/OFF · Esc 전체 정지")

    def _build_keyboard_controls(self, parent):
        self._kb_active = False
        self._kb_joint = 0
        self._kb_step = self.KB_STEPS_DEG.index(1.0)
        self._kb_rail_dir = 0          # 레일 이동 중 방향 (+1/-1), 0 = 정지
        self._kb_rail_since = 0.0
        self._kb_rail_mm = None        # 아두이노 "POSITION: x mm" 응답으로 갱신 (None = 모름 / INIT 전)
        self._kb_suction = None        # 아두이노 응답으로 갱신 (None = 모름)
        self.kb_status = tk.StringVar()
        self.kb_joints = tk.StringVar(value="goal  -\nactual -")

        frame = ttk.LabelFrame(parent, text="키보드 모드 (팔 · 레일 · 흡착)")
        frame.pack(fill="x", padx=10, pady=4)
        r1 = ttk.Frame(frame); r1.pack(fill="x", padx=8, pady=6)
        self.kb_button = ttk.Button(r1, text="키보드 모드 시작", width=18, command=self._toggle_keyboard)
        self.kb_button.pack(side="left", padx=4)
        ttk.Label(r1, text="레일 step (mm)").pack(side="left", padx=(16, 4))
        self.kb_rail_step = tk.StringVar(value="100")
        ttk.Entry(r1, textvariable=self.kb_rail_step, width=6).pack(side="left")
        ttk.Label(r1, text="Ctrl+화살표").pack(side="left", padx=(8, 4))
        self.kb_rail_fine = tk.StringVar(value="50")
        ttk.Entry(r1, textvariable=self.kb_rail_fine, width=6).pack(side="left")
        ttk.Label(r1, text="p 목표 (mm)").pack(side="left", padx=(8, 4))
        self.kb_rail_goto = tk.StringVar(value="600")
        ttk.Entry(r1, textvariable=self.kb_rail_goto, width=6).pack(side="left")
        ttk.Label(r1, text="팔 속도는 Arm 탭의 '팔 속도 (deg/s)' · 실물/시뮬은 '실물 연동' 체크",
                  foreground="#666").pack(side="left", padx=12)

        # 키 입력을 받는 영역 — 모드 시작 시 여기로 포커스 (입력칸에 쓰는 키와 겹치지 않게)
        self.kb_pad = tk.Frame(frame, takefocus=1, highlightthickness=2, highlightcolor="#2a7a2a",
                               highlightbackground="#bbbbbb")
        self.kb_pad.pack(fill="x", padx=8, pady=(0, 6))
        self.kb_pad.bind("<Button-1>", lambda _e: self.kb_pad.focus_set())
        ttk.Label(self.kb_pad, textvariable=self.kb_status, font=(MONO_FONT, 11)).pack(anchor="w", padx=6, pady=(4, 0))
        ttk.Label(self.kb_pad, textvariable=self.kb_joints, font=(MONO_FONT, 10)).pack(anchor="w", padx=6)
        ttk.Label(self.kb_pad, text=self.KB_HELP, foreground="#555", wraplength=760,
                  justify="left").pack(anchor="w", padx=6, pady=(2, 6))
        self._kb_update_status()

    def _kb_update_status(self):
        suction = {None: "?", True: "ON", False: "OFF"}[self._kb_suction]
        rail = {0: "정지", 1: "+ 이동 중", -1: "− 이동 중"}[self._kb_rail_dir]
        pos = getattr(self, "_kb_rail_mm", None)
        rail += f" ({pos:.1f} mm)" if pos is not None else " (위치 ?)"
        self.kb_status.set(
            f"{'● 켜짐' if self._kb_active else '○ 꺼짐'}   관절 J{self._kb_joint + 1}   "
            f"step {self.KB_STEPS_DEG[self._kb_step]:g}°   레일 {rail}   흡착 {suction}")

    def _toggle_keyboard(self):
        if self._kb_active:
            self._stop_keyboard()
        else:
            self._start_keyboard()

    def _start_keyboard(self):
        if self._busy():
            self.log_q.put(("warn", "실행 중인 동작을 먼저 정지한 뒤 키보드 모드를 시작하세요.\n"))
            return
        try:
            speed = float(self.arm_speed.get())
        except ValueError:
            speed = math.nan
        if not (0 < speed <= ARM_MAX_SPEED_DEG_S):
            self.log_q.put(("err", f"팔 속도는 0 초과 {ARM_MAX_SPEED_DEG_S:g} deg/s 이하여야 합니다.\n"))
            return
        use_real = self.use_real_call.get()
        if use_real and self.nav.can_link.mode_pending:
            self.log_q.put(("warn", "CAN/MOVE_J 전환 결과를 확인한 뒤 키보드 모드를 시작하세요.\n"))
            return
        self._stop_mirror()
        if use_real:
            robot_init = (
                "from arm import run_keyboard\n"
                "    def show_joints(q_deg):\n"
                "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                "        on_step()"
            )
            call = f"run_keyboard({self.can.get().strip()!r}, on_feedback=show_joints, speed_deg_s={speed!r})"
        else:
            robot_init = (
                "import teleop\n"
                "    def sim_read():\n"
                "        return np.degrees(s.d.qpos[1:7])\n"
                "    def sim_command(q_deg):\n"
                "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                "        on_step()"
            )
            call = f"teleop.run(sim_read, sim_command, None, {speed!r})"
        self._start_sim_job("keyboard", robot_init, call, mirror=use_real, stdin=True)
        if not self.runner.is_running():
            return
        self._kb_active = True
        self.kb_button.config(text="키보드 모드 종료")
        self.root.bind_all("<KeyPress>", self._on_kb_key)
        self.kb_pad.focus_set()
        if LINK.connected:
            LINK.send("POS")           # 레일 현재 위치 받아 두기 (화살표 = MOVE 현재±step)
        self.log_q.put(("note", f"[키보드] {'실물' if use_real else '시뮬'} 조작 시작 · "
                                f"키 입력 영역(초록 테두리)을 클릭해 포커스를 두세요.\n"))
        self._kb_update_status()

    def _stop_keyboard(self):
        if self._kb_active:
            self.root.unbind_all("<KeyPress>")
            self._kb_active = False
            if self._kb_rail_dir and LINK.connected:
                LINK.send("STOP")
            self._kb_rail_dir = 0
            if self.runner.is_running() and self._job_kind == "keyboard":
                self.runner.send_line("QUIT")   # 정상 종료 (자세 유지) — 안 끝나면 SIGTERM
                for _ in range(20):
                    if not self.runner.is_running():
                        break
                    time.sleep(.05)
                if self.runner.is_running():
                    self.runner.stop()
        try:
            self.kb_button.config(text="키보드 모드 시작")
            self._kb_update_status()
        except tk.TclError:
            pass

    def _keyboard_job_ended(self):
        """팔 조작 subprocess 가 끝남 (종료·오류) → 키 입력도 끔."""
        if self._kb_active:
            self.log_q.put(("warn", "[키보드] 팔 조작 프로세스가 끝나 키보드 모드를 종료합니다.\n"))
            self._stop_keyboard()

    def _on_kb_key(self, event):
        if not self._kb_active:
            return
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)):
            return          # 입력칸에 글자 쓰는 중
        key = event.keysym
        joint = self._kb_joint
        step = self.KB_STEPS_DEG[self._kb_step]
        if key in "123456" and len(key) == 1:
            self._kb_joint = int(key) - 1
        elif key in ("Left", "Right"):
            self.runner.send_line(f"STEP {joint + 1} {step if key == 'Right' else -step:g}")
        elif key == "bracketleft":
            self._kb_step = max(0, self._kb_step - 1)
        elif key == "bracketright":
            self._kb_step = min(len(self.KB_STEPS_DEG) - 1, self._kb_step + 1)
        elif key == "0":
            self.runner.send_line("ZERO")
        elif key in ("Up", "Down"):
            fine = bool(event.state & 0x0004)   # Ctrl 누른 채
            self._kb_rail(+1 if key == "Up" else -1, fine)
        elif key in ("q", "Q"):
            self._kb_toggle_suction()
        elif key in ("p", "P"):
            self._kb_rail_goto()
        elif key in ("o", "O"):
            self._kb_rail_goto(0.0)
        elif key == "Escape":
            self.runner.send_line("HOLD")
            if LINK.connected and self._kb_rail_dir:
                LINK.send("STOP")
        else:
            return
        self._kb_update_status()
        return "break"      # 노트북 탭 전환 등 기본 키 동작 막기

    def _kb_rail(self, direction, fine=False):
        """레일 이동. INIT 으로 위치를 알면 Rail 탭 MOVE 처럼 'MOVE 현재±step' (0~1000 mm 로 제한).
        위치를 모르면(INIT 전) 펌웨어 JOG 상대 이동 — JOG 가 들어간 펌웨어를 올린 경우에만 동작."""
        if not LINK.connected:
            self.log_q.put(("warn", "[키보드] 레일: 아두이노를 먼저 연결하세요.\n"))
            return
        # 응답(DONE 등)을 놓쳤을 때 영원히 막히지 않도록 15 s 뒤엔 정지로 간주
        if self._kb_rail_dir and time.monotonic() - self._kb_rail_since > 15:
            self._kb_rail_dir = 0
        if self._kb_rail_dir == -direction:
            LINK.send("STOP")         # 이동 중 반대 키 → 정지
            return
        if self._kb_rail_dir == direction:
            return                    # 같은 방향 이동 중 (키 반복) → 무시
        try:
            step = float((self.kb_rail_fine if fine else self.kb_rail_step).get())
        except ValueError:
            step = math.nan
        # MOVE(위치 앎)는 레일 전체 길이까지, JOG(INIT 전)는 펌웨어 한계 200 mm 까지
        limit = 1000.0 if self._kb_rail_mm is not None else 200.0
        if not (0 < step <= limit):
            self.log_q.put(("err", f"[키보드] 레일 step 은 0 초과 {limit:g} mm 이하 숫자"
                                   + ("" if limit == 1000.0 else " (INIT 전 JOG 한계)") + ".\n"))
            return
        if self._kb_rail_mm is not None:
            target = min(1000.0, max(0.0, self._kb_rail_mm + direction * step))
            if abs(target - self._kb_rail_mm) < 1e-3:
                self.log_q.put(("warn", f"[키보드] 레일 끝입니다 ({target:g} mm).\n"))
                return
            command = f"MOVE {target:.3f}"
        else:
            command = f"JOG {direction * step:+g}"
            self.log_q.put(("warn", "[키보드] 레일 위치를 모름 (INIT 전?) → JOG 상대 이동 시도. "
                                    "INIT 했다면 Rail 탭 'POS' 로 위치를 받아 오세요.\n"))
        if LINK.send(command):
            self._kb_rail_dir = direction
            self._kb_rail_since = time.monotonic()

    def _kb_rail_goto(self, target=None):
        """p: 레일을 목표 위치(기본 600 mm)로, o: 원점(0 mm)으로 한 번에 이동 — Rail 탭 MOVE 와 같음."""
        if not LINK.connected:
            self.log_q.put(("warn", "[키보드] 레일: 아두이노를 먼저 연결하세요.\n"))
            return
        if self._kb_rail_dir and time.monotonic() - self._kb_rail_since <= 15:
            LINK.send("STOP")         # 이동 중에 누르면 정지 (다시 누르면 출발)
            return
        if target is None:
            try:
                target = float(self.kb_rail_goto.get())
            except ValueError:
                target = math.nan
        if not (0 <= target <= 1000):
            self.log_q.put(("err", "[키보드] 레일 목표는 0 ~ 1000 mm 숫자.\n"))
            return
        if self._kb_rail_mm is None:
            self.log_q.put(("warn", "[키보드] 레일 위치를 모름 — INIT(또는 실측 위치 적용) 후 사용하세요. "
                                    "INIT 했다면 Rail 탭 'POS' 를 한 번 누르세요.\n"))
            return
        if abs(target - self._kb_rail_mm) < 1e-3:
            self.log_q.put(("note", f"[키보드] 레일이 이미 {target:g} mm 입니다.\n"))
            return
        if LINK.send(f"MOVE {target:.3f}"):
            self._kb_rail_dir = 1 if target > self._kb_rail_mm else -1
            self._kb_rail_since = time.monotonic()

    def _kb_toggle_suction(self):
        if not LINK.connected:
            self.log_q.put(("warn", "[키보드] 흡착: 아두이노를 먼저 연결하세요.\n"))
            return
        LINK.send("OFF" if self._kb_suction else "ON")

    def on_output(self, text: str):
        line = text.strip()
        if line.startswith("[KB] "):   # 팔 조작 상태 — 로그 대신 키보드 탭에 표시
            try:
                goal, actual = (part.split("=", 1)[1] for part in line[5:].split())
                fmt = lambda values: " ".join(f"{float(v):7.1f}" for v in values.split(","))
                self.kb_joints.set(f"goal   {fmt(goal)}\nactual {fmt(actual)}")
            except (ValueError, tk.TclError):
                pass
            return True
        # 아두이노 응답으로 레일·흡착 상태 갱신
        if line in ("DONE", "STOPPED", "ALREADY STOPPED", "RETURNED TO HOME") or line.startswith("ERROR"):
            if not line.startswith("ERROR: Motor busy"):
                self._kb_rail_dir = 0
        if line.startswith("POSITION: "):
            value = line[len("POSITION: "):].split()[0]
            try:
                self._kb_rail_mm = float(value)
            except ValueError:
                self._kb_rail_mm = None      # "POSITION: UNKNOWN" (INIT 전)
        elif line in ("INITIALIZED",):
            self._kb_rail_mm = 0.0
        elif line == "SUCTION ON":
            self._kb_suction = True
        elif line == "SUCTION OFF":
            self._kb_suction = False
        if hasattr(self, "kb_status"):
            self._kb_update_status()
        return super().on_output(text)

    def destroy(self):
        if getattr(self, "_kb_active", False):
            self._stop_keyboard()
        super().destroy()
        geometry, minsize = self._saved_geometry
        self.root.minsize(*minsize)
        self.root.geometry(geometry)


# ============================================================
#  엔트리
# ============================================================
def main():
    print(f"[gui] 시작  python={sys.executable}  platform={sys.platform}", flush=True)
    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"[gui] tk.Tk() 실패: {e}  (conda install -c conda-forge tk)", flush=True)
        sys.exit(1)

    # 모든 화면이 이 크기 안에 들어가도록 고정. 화면 전환 시 크기 변화 없음.
    root.title("ManiBox")
    root.geometry("1000x720+120+60")
    root.minsize(1000, 720)
    _apply_fonts(root)
    _apply_icon(root)

    nav = Navigator(root)
    nav.go(WelcomeScreen)

    def close_window():
        if isinstance(nav.current, (ArmDevScreen, CameraDevScreen)):
            nav.current.destroy()
        nav.close_devices()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_window)
    _front(root)
    print("[gui] 창 표시됨.", flush=True)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("[gui] 종료 (Ctrl-C)", flush=True)
        close_window()
    finally:
        LINK.disconnect()


if __name__ == "__main__":
    main()
