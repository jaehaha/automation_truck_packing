"""ManiBox 런처 — 멀티화면 GUI.

구조 (pipeline/file_call_flow.md ## GUI FLOW 참조):

  [Welcome 화면]
       ├─ 실행 ────────▶ [실행 입력]  ──(다음)──▶ [추론 진행]  ──▶ [적재 실행]
       │                     │        (스킵)           │             (sim 뷰어 자동 띄움)
       │                     └──────────────▶ [적재 실행]
       │
       └─ 개발자 모드 ──▶ [개발자 메뉴]
                              ├─ 알고리즘 개발
                              └─ 통합 제어    (카메라 2 대 + sim + arm/rail/suction/키보드/XYZ 제어)
                                  (개별 arm / suction / camera / rail 화면 클래스는 남아 있지만 메뉴에는 없음)

실행:
    python gui.py          # tkinter (표준 라이브러리).
"""
from __future__ import annotations

import glob
import math
import itertools
import json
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
from modules.camera.using import devices as camdev

ROOT = Path(__file__).resolve().parent
IS_MAC = sys.platform == "darwin"
ARM_MAX_SPEED_DEG_S = 150.0  # modules/arm/skills.py REAL_MAX_SPEED_DEG_S 와 같게 유지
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
            tkfont.nametofont(name, root).configure(family=UI_FONT, size=10)
        except tk.TclError:
            pass
    try:
        tkfont.nametofont("TkFixedFont", root).configure(family=MONO_FONT, size=10)
    except tk.TclError:
        pass


# 색 (sv_ttk light 테마와 어울리는 값)
COLOR_ACCENT = "#0067c0"     # 주요 동작 버튼 · 선택 강조
COLOR_OK = "#1f7a3a"         # 연결됨 · 완료
COLOR_WARN = "#9a5b00"
COLOR_ERR = "#c42b1c"
COLOR_MUTED = "#6b6b6b"      # 설명 글자
COLOR_PANEL = "#ffffff"      # 로그·입력 바탕


def _apply_theme(root: tk.Tk) -> None:
    """sv_ttk(Sun Valley) 라이트 테마 + 공통 스타일. sv_ttk 가 없으면 clam 으로 최소한만 정리."""
    style = ttk.Style(root)
    try:
        import sv_ttk
        sv_ttk.set_theme("light", root)
    except ImportError:
        print("[gui] sv_ttk 없음 (pip install sv-ttk) — 기본 테마로 표시", flush=True)
        style.theme_use("clam")
        style.configure("Accent.TButton", foreground=COLOR_ACCENT)
    style.configure("TLabelframe", padding=(10, 6, 10, 8))
    style.configure("TLabelframe.Label", font=(UI_FONT, 10, "bold"), foreground=COLOR_MUTED)
    style.configure("TNotebook.Tab", padding=(14, 6))
    style.configure("TButton", padding=(10, 5))
    style.configure("Title.TLabel", font=(UI_FONT, 18, "bold"))
    style.configure("Hero.TLabel", font=(UI_FONT, 40, "bold"))
    style.configure("Sub.TLabel", font=(UI_FONT, 13), foreground=COLOR_MUTED)
    style.configure("Muted.TLabel", foreground=COLOR_MUTED)
    style.configure("Stop.TButton", foreground=COLOR_ERR)
    style.map("Stop.TButton", foreground=[("disabled", COLOR_MUTED), ("!disabled", COLOR_ERR)])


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
        ttk.Label(bar, text=title, style="Title.TLabel").pack(side="left", padx=16)
        return bar

    # ---------- 공통: 로그 영역 ----------
    def make_log(self, parent=None, height=12) -> scrolledtext.ScrolledText:
        parent = parent if parent is not None else self.container
        logf = ttk.LabelFrame(parent, text="로그")
        logf.pack(fill="both", expand=True, padx=10, pady=10)
        log = scrolledtext.ScrolledText(logf, height=height, wrap="word",
                                         font=(MONO_FONT, 10), relief="flat", borderwidth=0,
                                         background=COLOR_PANEL, highlightthickness=1,
                                         highlightbackground="#e0e0e0", padx=6, pady=4)
        log.pack(fill="both", expand=True, padx=2, pady=2)
        for tag, color in (("cmd", COLOR_ACCENT), ("warn", COLOR_WARN),
                           ("err", COLOR_ERR), ("done", COLOR_OK), ("note", COLOR_MUTED)):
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
    """스크린 전환 + 상단 장치 바 (Arduino · PiPER · wrist · overview).

    장치 연결은 상단 바 타일에서만 한다: 마우스를 올리면 테두리가 생기고, 클릭하면 연결,
    다시 클릭하면 연결 끊기. 연결은 화면을 옮겨도 유지되고, 각 화면은 연결된 장치를 쓰기만 한다.
    """

    DEVICES = ("arduino", "piper", "wrist", "overview")
    CAMERA_ROLES = ("wrist", "overview")
    TILE_HOVER = COLOR_ACCENT   # 마우스를 올렸을 때 테두리 색
    TILE_ON = COLOR_OK          # 연결됨 글자색
    TILE_OFF = COLOR_MUTED

    def __init__(self, root: tk.Tk):
        self.root = root
        self.current: Screen | None = None
        # PiPER CAN
        self.can_interface = "can0"
        self.can_link = PiperCanLink()
        self.can_feedback = set()
        self._can_activation = None       # (Popen, 터미널 명령) — pkexec 로 can0 올리는 중
        self._can_connected_at = 0.0
        self._can_reported = {}           # 로그에 남긴 마지막 CAN 상태 (같은 줄 반복 방지)
        # 카메라는 /dev/videoN 번호가 아니라 장치 키로 고른다 (허브 리셋 후 번호가 바뀌어도 같은 카메라).
        # 마지막 선택은 modules/camera/camera_config.json 의 roles.<role>.device 에 저장된다.
        cams = camdev.list_cameras()
        self.camera_devices = {
            role: tk.StringVar(master=root, value=(camdev.saved_key(role) if camdev.saved_key(role) is not None
                                                   else camdev.default_key(role, cams)))
            for role in self.CAMERA_ROLES
        }
        self.camera_frames = {}        # role -> 마지막 프레임 받은 시각
        self.camera_markers = {}       # role -> ({ID: 코너 픽셀}, 영상 w, h, 시각) — ArUco 표시가 켜져 있을 때만
        self.camera_latest = {}        # role -> (번호, RGB 프레임 또는 상태 문자열) — 화면이 그려 간다
        self.camera_titles = {}        # role -> 패널 제목 (장치 이름 · /dev/videoN)
        self._camera_workers = {}      # role -> (stop Event, Thread)
        self._camera_seq = itertools.count(1)
        self._camera_list = (0.0, cams)   # (갱신 시각, 목록) — 상태바가 매 100 ms 장치를 다시 훑지 않게
        # ArUco 표시 — 카메라 화면 체크박스와 연결, 캡처 스레드는 _aruco_enabled 만 읽는다
        self.camera_aruco = tk.BooleanVar(master=root, value=True)
        self._aruco_enabled = True
        self.camera_aruco.trace_add("write", lambda *_: setattr(self, "_aruco_enabled",
                                                                bool(self.camera_aruco.get())))

        bar = ttk.LabelFrame(root, text="장치 연결  (클릭: 연결 / 다시 클릭: 연결 끊기)")
        bar.pack(fill="x", padx=10, pady=(6, 0))
        background = ttk.Style(root).lookup("TFrame", "background") or root.cget("background")
        # 맨 왼쪽: 모두 연결 / 모두 해제 (글자는 상태에 따라 _refresh_devices 가 바꾼다)
        self.all_button = ttk.Button(bar, text="모두 연결", width=10, command=self.toggle_all)
        self.all_button.grid(row=0, column=0, padx=(6, 2), pady=4)
        self.device_tiles = {}
        for column, device in enumerate(self.DEVICES, start=1):
            bar.columnconfigure(column, weight=1, uniform="device")
            tile = tk.Label(bar, anchor="center", cursor="hand2", background=background, pady=3,
                            highlightthickness=2, highlightbackground=background, highlightcolor=background)
            tile.grid(row=0, column=column, sticky="ew", padx=4, pady=4)
            tile.bind("<Enter>", lambda _e, t=tile: t.configure(highlightbackground=self.TILE_HOVER))
            tile.bind("<Leave>", lambda _e, t=tile, bg=background: t.configure(highlightbackground=bg))
            tile.bind("<Button-1>", lambda _e, d=device: self.toggle_device(d))
            self.device_tiles[device] = tile
        self._refresh_devices()

    def device_on(self, device: str) -> bool:
        """연결됐거나 연결 중인지 (클릭하면 끊기는 상태)."""
        if device == "arduino":
            return LINK.connected or LINK._connecting
        if device == "piper":
            link = self.can_link
            return link.bus is not None or link.want_connected or self._can_activation is not None
        return self.camera_connected(device)

    def _all_targets(self):
        """'모두' 버튼이 다루는 장치 — 카메라를 고르지 않은 역할은 뺀다."""
        return [d for d in self.DEVICES if d not in self.CAMERA_ROLES or self.camera_devices[d].get()]

    def toggle_all(self):
        """하나라도 꺼져 있으면 꺼진 것만 모두 연결, 전부 연결돼 있으면 모두 해제."""
        targets = self._all_targets()
        if all(self.device_on(d) for d in targets):
            for device in targets:
                self.toggle_device(device)
        else:
            for device in targets:
                if not self.device_on(device):
                    self.toggle_device(device)

    def _log(self, tag: str, text: str):
        if self.current is not None:
            self.current.log_q.put((tag, text))

    # ---------- 클릭: 연결 / 연결 끊기 ----------
    def toggle_device(self, device: str):
        if device == "arduino":
            self._toggle_arduino()
        elif device == "piper":
            self._toggle_piper()
        else:
            self._toggle_camera(device)

    @staticmethod
    def _arduino_port() -> str:
        """마지막으로 쓴 포트가 있으면 그대로, 없으면 연결된 아두이노 포트를 찾는다."""
        if Path(LINK.port).exists():
            return LINK.port
        patterns = ("/dev/tty.usbmodem*", "/dev/cu.usbmodem*") if IS_MAC else ("/dev/ttyACM*", "/dev/ttyUSB*")
        for pattern in patterns:
            found = sorted(glob.glob(pattern))
            if found:
                return found[0]
        return LINK.port

    def _toggle_arduino(self):
        if LINK._connecting:
            return
        if LINK.connected:
            LINK.disconnect()
            return
        port = self._arduino_port()
        self._log("note", f"[Arduino] {port} 연결 중… (아두이노 리셋 대기 2 s)\n")
        # 포트를 열면 아두이노가 리셋되어 레일 위치를 잊으므로, 연결되자마자 INIT (지금 위치 = 0 mm, 레일은 안 움직임)
        LINK.connect(port, lambda ok: ok and LINK.send("INIT"))

    def _toggle_piper(self):
        interface, link = self.can_interface, self.can_link
        if self._can_activation is not None:
            return                                  # 관리자 인증 대기 중
        if link.bus is not None or link.want_connected:
            link.disconnect()
            self.can_feedback.clear()
            self._can_reported.clear()
            self._log("note", f"[{interface}] PiPER CAN 피드백 연결을 끊었습니다.\n")
            return
        try:
            self._open_can()
        except CanInterfaceDown:
            self._activate_can()
        except (OSError, ImportError) as error:
            self._log("err", f"PiPER CAN 연결 실패 · {error}\n")

    def _open_can(self):
        self.can_link.connect(self.can_interface)
        self._can_connected_at = time.monotonic()
        self._can_reported.clear()

    def _activate_can(self):
        interface = self.can_interface
        pkexec, ip = shutil.which("pkexec"), shutil.which("ip")
        command = ["ip", "link", "set", interface, "up", "type", "can", "bitrate", "1000000"]
        if not pkexec or not ip:
            self._log("err", f"PiPER CAN 연결 실패 · 터미널에서 {shlex.join(['sudo', *command])} "
                             "실행 후 다시 클릭하세요.\n")
            return
        try:
            process = subprocess.Popen([pkexec, ip, *command[1:]], stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, text=True)
        except OSError as error:
            self._log("err", f"PiPER CAN 연결 실패 · {error}\n")
            return
        self._can_activation = (process, command)
        self._log("note", f"[{interface}] 비활성 상태 · 관리자 인증 후 활성화합니다.\n")

    def _poll_can_activation(self):
        process, command = self._can_activation
        if process.poll() is None:
            return
        self._can_activation = None
        _, error = process.communicate()
        if process.returncode:
            reason = error.strip() or f"{self.can_interface} 활성화 실패 (코드 {process.returncode})"
            self._log("err", f"PiPER CAN 연결 실패 · {reason}\n터미널 명령 · {shlex.join(['sudo', *command])}\n")
            return
        try:
            self._open_can()
        except (OSError, ImportError) as error:
            self._log("err", f"PiPER CAN 연결 실패 · {error}\n")

    def camera_connected(self, role: str) -> bool:
        worker = self._camera_workers.get(role)
        return worker is not None and worker[1].is_alive()

    def _camera_put(self, role, item):
        self.camera_latest[role] = (next(self._camera_seq), item)

    def _toggle_camera(self, role: str):
        if self.camera_connected(role):
            self._stop_camera(role)
            self._log("note", f"[{role}] 카메라 연결을 끊었습니다.\n")
            return
        key = self.camera_devices[role].get()
        if not key:
            self._log("err", f"[{role}] 쓸 카메라를 먼저 고르세요 (Camera / 통합 제어 화면의 카메라 선택).\n")
            return
        other = next(r for r in self.CAMERA_ROLES if r != role)
        if self.camera_connected(other) and self.camera_devices[other].get() == key:
            self._log("err", f"[{role}] {other} 와 같은 카메라입니다 · 서로 다른 카메라를 고르세요.\n")
            return
        try:
            import cv2
        except ImportError as error:
            self._log("err", f"카메라 모듈을 불러올 수 없습니다: {error}\n")
            return
        try:
            camdev.save_key(role, key)          # 다음 실행 때도 같은 카메라
        except OSError as error:
            self._log("warn", f"카메라 선택 저장 실패: {error}\n")
        stop = threading.Event()
        self._camera_put(role, "연결 중…")
        self.camera_titles.pop(role, None)
        worker = threading.Thread(target=self._capture_camera, args=(cv2, role, key, stop), daemon=True)
        self._camera_workers[role] = (stop, worker)
        worker.start()

    def _stop_camera(self, role: str):
        worker = self._camera_workers.pop(role, None)
        if worker is not None:
            worker[0].set()
        self.camera_frames.pop(role, None)
        self.camera_markers.pop(role, None)
        self.camera_titles.pop(role, None)
        self._camera_put(role, None)

    def _capture_camera(self, cv2, role, key, stop):
        """장치 키로 카메라를 찾아 연다. 끊기면 (USB 허브 리셋 등) 놓아 주고, 다시 나타나면 자동 재연결."""
        try:   # modules/camera/using/preview.py — 검출 + 거리 + CF 좌표 (설정: modules/camera/camera_config.json)
            sys.path.insert(0, str(ROOT / "modules" / "camera" / "using"))
            from preview import PreviewAnnotator
            annotator = PreviewAnnotator(role)
        except Exception as error:   # 설정 파일 오류 등 — 미리보기는 계속
            annotator = None
            self._log("warn", f"{role}: ArUco 표시를 켤 수 없어 영상만 표시합니다 · {error}\n")
        name = key.split("|")[0]
        capture, lost = None, False   # lost: 끊김을 이미 알렸는지 (같은 경고 반복 방지)
        try:
            while not stop.is_set():
                dev = camdev.resolve(key)
                if dev is not None:   # 해상도는 camera_config.json 의 roles.<role>.capture_size
                    capture = camdev.open_capture(cv2, dev, camdev.capture_size(role))
                if capture is None:
                    if not lost:
                        self._log("err", f"{role} ({name}): 영상 장치를 열 수 없습니다. "
                                         "연결되면 자동으로 다시 엽니다.\n")
                        self._camera_put(role, "장치 없음 · 연결 대기 중…")
                        lost = True
                    stop.wait(1.0)
                    continue
                self.camera_titles[role] = f"{role} · {dev.label} · {dev.node}"
                opened_at, reconnected = time.monotonic(), lost
                if lost:
                    self._log("note", f"{role}: {dev.label} 다시 연결됨 ({dev.node})\n")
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
                        self.camera_markers[role] = (annotator.found, frame.shape[1], frame.shape[0],
                                                     time.monotonic())
                        while annotator.notes:
                            self._log("warn", f"[{annotator.notes.pop(0)}]\n")
                        # 인식된 ID 목록이 바뀌어 5 프레임 유지될 때만 로그 (깜빡임으로 로그가 넘치지 않게)
                        ids = sorted(m["id"] for m in markers)
                        pending_n = pending_n + 1 if ids == pending_ids else 1
                        pending_ids = ids
                        if pending_n == 5 and ids != logged_ids:
                            text = ", ".join(f"ID{m['id']} {m['dist_m']:.2f}m {m['frame']}("
                                             + ", ".join(f"{v:+.3f}" for v in m["xyz"]) + ")"
                                             for m in sorted(markers, key=lambda m: m["id"]))
                            self._log("note", f"[{role}] ArUco {text or '없음'}\n")
                            logged_ids = ids
                    else:
                        logged_ids, pending_ids, pending_n = None, None, 0
                        self.camera_markers.pop(role, None)
                    self.camera_frames[role] = time.monotonic()
                    self._camera_put(role, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                capture.release()   # 끊긴 장치를 바로 놓아야 OpenCV/V4L2 오류가 반복되지 않는다
                capture = None
                if not stop.is_set() and reconnected and time.monotonic() - opened_at < 15:
                    # 다시 열자마자 또 끊김 = 스트림을 여는 것 자체가 USB 리셋을 일으키는 상황.
                    # 계속 재시도하면 같은 허브의 Arduino·CAN 까지 3초마다 끊기므로 여기서 멈춘다.
                    self._camera_put(role, "영상 중단 · USB 연결 확인")
                    self._log("err", f"{role} ({dev.label}): 다시 연결한 직후 또 끊겨 재연결을 중단합니다. "
                                     "카메라를 PC USB 포트에 직접 꽂은 뒤 상단 바에서 다시 연결하세요.\n")
                    return
                if not stop.is_set():
                    self._log("warn", f"{role} ({dev.node}): 영상이 끊겼습니다 (USB 연결·대역폭 확인). "
                                      "다시 연결을 시도합니다.\n")
                    self._camera_put(role, "연결 끊김 · 재연결 중…")
                    lost = True
                    stop.wait(1.0)
        except cv2.error as error:
            if not stop.is_set():
                self._camera_put(role, "영상 없음 · 로그 확인")
                self._log("err", f"{role} ({name}): {error}\n")
        finally:
            if capture is not None:
                capture.release()

    # ---------- 상태 표시 (100 ms 마다) ----------
    def _refresh_devices(self):
        now = time.monotonic()
        if LINK.connected:
            arduino = (f"Arduino ({Path(LINK.port).name})", "연결 완료", True)
        else:
            arduino = ("Arduino", "연결 중…" if LINK._connecting else "연결 안 됨", False)
        statuses = {"arduino": arduino, "piper": self._piper_status(now)}

        if now - self._camera_list[0] > 1.0:
            self._camera_list = (now, camdev.list_cameras())
        for role, key_var in self.camera_devices.items():
            dev = camdev.resolve(key_var.get(), self._camera_list[1]) if key_var.get() else None
            name = role if dev is None else f"{role} ({dev.label})"
            if self.camera_connected(role):
                receiving = now - self.camera_frames.get(role, 0) < 1
                statuses[role] = (name, "영상 수신 중" if receiving else "연결 중…", receiving)
            elif not key_var.get():
                statuses[role] = (role, "카메라 미선택", False)
            else:
                statuses[role] = (name, "연결 안 됨" if dev is not None else "장치 없음", False)

        for device, (name, state, connected) in statuses.items():
            self.device_tiles[device].configure(text=f"{name} · {state}",
                                                foreground=self.TILE_ON if connected else self.TILE_OFF)
        all_on = all(self.device_on(d) for d in self._all_targets())
        self.all_button.configure(text="모두 해제" if all_on else "모두 연결")
        self._device_after = self.root.after(100, self._refresh_devices)

    def _piper_status(self, now):
        """PiPER 타일 상태 + 상태가 바뀔 때만 로그 (진단, 피드백 수신/끊김, CAN/MOVE_J 모드)."""
        name, link = self.can_interface, self.can_link
        title = f"PiPER ({name})"
        if self._can_activation is not None:
            self._poll_can_activation()
            if self._can_activation is not None:
                return title, "활성화 중 · 관리자 인증 대기", False
        received = set()
        if link.bus is not None or link.want_connected:
            try:
                received = link.poll()   # USB 재연결·수신 오류는 내부에서 자동 재연결
            except OSError as error:
                link.disconnect()
                link.events.append(("err", f"[{name}] PiPER CAN 수신 오류 · {error}\n"))
        events, link.events = link.events, []
        for event in events:
            self._log(*event)
        self.can_feedback = received
        if link.bus is None and not link.want_connected:
            return title, "연결 안 됨", False

        ready = len(received) == len(FEEDBACK_IDS)
        diagnosis = link.diagnosis
        if link.bus is None:
            state = "자동 재연결 대기"
        elif ready and link.mode_ready:
            state = "연결 완료"
        elif link.mode_pending:
            state = "CAN/MOVE_J 전환 대기"
        elif not ready and diagnosis:
            state = diagnosis
        elif link.mode_error:
            state = "CAN/MOVE_J 전환 실패"
        elif ready:
            state = "피드백 수신 · 모드 확인 중"
        elif now - self._can_connected_at < 2:
            state = "피드백 대기 중"
        else:
            state = f"피드백 {len(received)}/{len(FEEDBACK_IDS)}"

        reported = self._can_reported
        if diagnosis and diagnosis != reported.get("diagnosis"):
            self._log("warn", f"[{name}] 진단 · {diagnosis}\n")
        reported["diagnosis"] = diagnosis
        if ready and reported.get("ready") is not True:
            self._log("done", f"[{name}] PiPER 연결 완료 (상태·관절 피드백 확인).\n")
        elif not ready and reported.get("ready") is True:
            self._log("warn", f"[{name}] PiPER 피드백이 끊겼습니다.\n")
        reported["ready"] = ready
        mode = (("done", f"[{name}] CAN/MOVE_J 모드 확인.\n") if link.mode_ready else
                ("err", f"[{name}] {link.mode_error}\n") if link.mode_error else None)
        if mode is not None and mode != reported.get("mode"):
            self._log(*mode)
        reported["mode"] = mode
        return title, state, ready and link.mode_ready

    def close_devices(self):
        self.root.after_cancel(self._device_after)
        for role in list(self._camera_workers):
            self._stop_camera(role)
        if self._can_activation is not None:
            self._can_activation[0].terminate()
        self.can_link.disconnect()

    def go(self, screen_cls, **kwargs):
        if self.current:
            self.current.destroy()
        self.current = screen_cls(self.root, self, **kwargs)
        self.current.build()
        LINK.attach(self.current.log_q)   # 로그 없는 화면에서도 연결 메시지가 다음 화면 로그로 이어지게


# ============================================================
#  화면들
# ============================================================
class WelcomeScreen(Screen):
    """메인화면 — 실행 / 개발자 모드 선택."""

    def build(self):
        self.root.title("ManiBox")

        wrap = (ttk.Frame(self.container))
        wrap.pack(expand=True, fill="both", padx=40, pady=40)

        ttk.Label(wrap, text="ManiBox", style="Hero.TLabel").pack(pady=(60, 4))
        ttk.Label(wrap, text="Automated Truck Packing", style="Sub.TLabel").pack(pady=(0, 48))

        btns = ttk.Frame(wrap); btns.pack(pady=10)
        ttk.Button(btns, text="▶  실행", width=18, style="Accent.TButton",
                   command=lambda: self.nav.go(ExecutionInputScreen)).pack(side="left", padx=10, ipady=8)
        ttk.Button(btns, text="⚙  개발자 모드", width=18,
                   command=lambda: self.nav.go(DeveloperMenuScreen)).pack(side="left", padx=10, ipady=8)
        ttk.Button(btns, text="◇  데모", width=18,
                   command=self._demo).pack(side="left", padx=10, ipady=8)
        ttk.Label(wrap, text="데모: 장치 모두 연결 → 실물 연동 → reset → moves_tmp.json 의 흡착점을 reset → XYZ 이동으로 차례대로 "
                             "(시뮬로만 보려면 통합 제어에서 실물 연동 없이 ▶ 데모)", style="Muted.TLabel").pack(pady=(24, 0))

    def _demo(self):
        """통합 제어 화면으로 가서 실물 데모를 자동으로 시작한다 (장치 연결 → 실물 연동 → reset → 데모)."""
        if not messagebox.askyesno(
                "데모",
                "모든 장치를 연결하고 실물 연동으로 바꾼 뒤,\n"
                "reset (레일 0 + 팔 mv_pos) 으로 이동하고 데모를 시작합니다.\n"
                "레일·팔 주변에 사람·물체가 없는지 확인하세요.\n\n진행할까요?", icon="warning", default="no"):
            return
        self.nav.go(IntegratedDevScreen)
        self.nav.current.demo_auto()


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
        ttk.Button(btns, text="■ Stop", width=10, style="Stop.TButton",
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
        ttk.Button(btns, text="▶ 적재 실행", width=20, style="Accent.TButton", command=self._run).pack(side="left", padx=4)
        ttk.Button(btns, text="■ Stop", width=10, style="Stop.TButton", command=self.runner.stop).pack(side="left", padx=4)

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
    """개발자 모드 — Algorithm Test, 통합 제어 (개별 arm/suction/camera/rail 화면은 통합 제어로 합쳐 메뉴에서 제외)."""

    def build(self):
        self.root.title("개발자 모드")
        self.header("개발자 모드", back_to=WelcomeScreen)

        grid = (ttk.Frame(self.container))
        grid.pack(expand=True, fill="both", padx=40, pady=20)

        items = [
            ("Algorithm Test",    AlgorithmDevScreen,  "입력 → 추론 → 완료 알림"),
            ("통합 제어",        IntegratedDevScreen,  "카메라 2 대 + 시뮬레이션 + arm / rail / suction / 키보드 / XYZ 한 화면"),
            # Arm / Suction / Camera / Rail 개별 화면(ArmDevScreen 등)은 통합 제어에 다 들어 있어 메뉴에서 뺐다. 클래스는 남아 있다.
        ]
        for i, (label, cls, desc) in enumerate(items):
            fr = ttk.Frame(grid); fr.pack(fill="x", pady=6)
            ttk.Button(fr, text=label, width=22, style="Accent.TButton" if i == 1 else "TButton",
                       command=lambda c=cls: self.nav.go(c)).pack(side="left", ipady=4)
            ttk.Label(fr, text=desc, style="Muted.TLabel").pack(side="left", padx=14)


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
        ttk.Button(btns, text="■ Stop", width=10, style="Stop.TButton", command=self.runner.stop).pack(side="left", padx=4)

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
    """arm — 함수 호출 테스트 (sim / 실물)."""

    # 로그를 남기지 않고, 함수 호출이 오면 먼저 멈추는 배경 sim 작업
    BACKGROUND_JOBS = ("mirror", "preview")
    # 실물 reset: 팔이 움직이기 시작하면 subprocess 가 이 줄을 찍고, GUI 가 레일에 MOVE 0 을 보낸다
    RAIL_RESET_MARKER = "[reset] 팔 이동 시작 · 레일 MOVE 0"
    PLAY_PREFIX = "[PLAY] "   # manager/test_play.py PLAY_PREFIX 와 같게 유지 (레일·흡착 요청 줄)
    PLAY_JOBS = ("test_play", "pack_cycle", "unload_cycle", "goto_xyz", "demo")   # 레일·흡착을 [PLAY] 요청으로 GUI 에 맡기는 작업

    def build(self):
        self.root.title("개발자 — arm")
        self.header("arm", back_to=DeveloperMenuScreen)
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
        fn = (ttk.LabelFrame(parent, text="함수 호출 테스트"))
        fn.pack(fill="x", padx=10, pady=4)
        row = ttk.Frame(fn); row.pack(fill="x", padx=8, pady=(6, 0))
        row_b = ttk.Frame(fn); row_b.pack(fill="x", padx=8, pady=(0, 6))
        for parent_row, label, func in ((row, "reset", "reset"),
                                        (row, "mv_pos", "mv_pos"),
                                        (row, "approach_to_buffer", "approach_to_buffer"),
                                        (row, "packing", "packing"),
                                        (row_b, "▶ test play", "test_play"),
                                        (row_b, "align", "align"),   # 속도는 skills.ALIGN_SPEED_DEG_S 고정
                                        (row_b, "alignment(unpack)", "alignment_unpack")):
            ttk.Button(parent_row, text=label, width=18,
                       command=lambda f=func: self._call(f)).pack(side="left", padx=4, pady=2)
        # 적재·하차 사이클 (manager/cycle.py) — 값은 manager/cycle.json, 확정할 것은 manager/cycle.md
        row_c = ttk.Frame(fn); row_c.pack(fill="x", padx=8, pady=(0, 6))
        for label, func in (("▶ 적재 사이클", "pack_cycle"), ("▶ 하차 사이클", "unload_cycle"),
                            ("▶ 데모", "demo")):   # demo.py: moves_tmp.json 의 점을 reset → XYZ 반복
            ttk.Button(row_c, text=label, width=18, style="Accent.TButton",
                       command=lambda f=func: self._call(f)).pack(side="left", padx=4, pady=2)
        ttk.Button(row_b, text="■ 중지", width=10, style="Stop.TButton",
                   command=self._stop_call).pack(side="left", padx=(12, 4), pady=2)

        # 실물 연동 체크 — 체크 해제 시 sim 만
        row2 = ttk.Frame(fn); row2.pack(fill="x", padx=8, pady=(0, 6))
        self.use_real_call = tk.BooleanVar(value=False)
        self._job_kind = None
        self._job_ok = False           # 지금 작업의 subprocess 가 'OK' 를 찍었는지
        self._last_job = (None, False) # 마지막으로 끝난 작업 (kind, ok) — 미러링 복귀 전에 기록
        self._rail_reset_job = False
        self._play_rail = "idle"       # test play 레일 상태: idle / moving / done / 실패 이유
        self._play_wait = None         # GUI 답을 기다리는 요청: "rail" / "SUCTION ON" / "SUCTION OFF"
        self.use_real_call.trace_add("write", self._on_real_toggle)
        # 통합 제어 화면은 제목 옆(헤더 바)에, Arm 화면은 여기(row2)에 둔다
        toggle_parent = getattr(self, "_real_toggle_bar", None) or row2
        ttk.Checkbutton(toggle_parent,
                        text="실물 연동 (체크 해제 시 sim 만)",
                        variable=self.use_real_call).pack(side="left", padx=(12, 0) if toggle_parent is not row2 else 0)
        ttk.Button(toggle_parent, text="모터 해제", width=10,   # 실물 전용 (휴식 자세 → 6축 힘 풀기)
                   command=self._release_motors).pack(side="left", padx=(12, 4))
        # 팔 관절 속도 (deg/s) — 실물 mv_pos 는 그대로, sim/dual 동작은 follow 배율로 환산
        ttk.Label(row2, text="팔 속도 (deg/s)").pack(side="left", padx=(16, 4))
        self.arm_speed = tk.StringVar(value="100.0")
        ttk.Entry(row2, textvariable=self.arm_speed, width=6).pack(side="left")
        ttk.Label(row2, text=f"(0 < v ≤ {ARM_MAX_SPEED_DEG_S:g})").pack(side="left", padx=(4, 0))

    def _stop_call(self):
        """실행 중인 함수 호출(sim/실물)을 중간에 멈춘다.

        SIGTERM → 스크립트 안에서 SystemExit 로 바뀌어 실물 이동 루프가 현재 자세 유지(hold) 후 종료.
        3 초 안에 안 끝나면 JobRunner 가 강제 kill.
        """
        if not self._busy():
            self.log_q.put(("warn", "중지할 동작이 없습니다."
                                    + (" (실물 미러링만 실행 중)" if self.runner.is_running() else "") + "\n"))
            return
        if (self._rail_reset_job or self._job_kind in self.PLAY_JOBS) and LINK.connected:
            LINK.send("STOP")   # reset / test play / 사이클 중 레일도 함께 정지 (흡착은 그대로 — 상자 낙하 방지)
        self.runner.stop()

    def on_output(self, text: str):
        if text.strip() == "OK" and self.runner.is_running():
            self._job_ok = True            # _start_sim_job 스크립트의 성공 표시 (데모 자동 시작이 본다)
        if self._rail_reset_job and text.startswith(self.RAIL_RESET_MARKER) and self.runner.is_running():
            LINK.send("MOVE 0.000")
        if self._job_kind in self.PLAY_JOBS and self.runner.is_running():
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

    def destroy(self):
        if self._sim_after is not None:
            self.root.after_cancel(self._sim_after)
        super().destroy()
        if self._sim_frames is not None:
            self._sim_frames.cleanup()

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

    def _release_wrist_preview(self):
        """GUI 가 잡고 있는 wrist 카메라를 놓는다 (실물 align 이 같은 장치를 직접 열 수 있게)."""
        worker = self.nav._camera_workers.get("wrist")
        if worker is not None:
            self.nav._stop_camera("wrist")
            worker[1].join(2.0)
            self.log_q.put(("note", "GUI wrist 카메라 연결을 해제하고 실행합니다.\n"))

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
        real_skills = ("reset", "mv_pos", "approach_to_buffer", "packing", "power_off", "align")   # PiperArm 으로 실물 구동되는 동작
        if use_real and func in real_skills and self.nav.can_link.mode_pending:
            self.log_q.put(("warn", f"CAN/MOVE_J 전환 결과를 확인한 뒤 {func}를 실행하세요.\n"))
            return
        if use_real and func in ("reset", *self.PLAY_JOBS) and not LINK.connected:
            self.log_q.put(("err", f"실물 {func} 은 레일·흡착도 함께 움직입니다 · 아두이노를 먼저 연결하세요 "
                                   "(상단 바의 Arduino 클릭).\n"))
            return
        if use_real and func in self.PLAY_JOBS and self.nav.can_link.mode_pending:
            self.log_q.put(("warn", f"CAN/MOVE_J 전환 결과를 확인한 뒤 {func} 를 실행하세요.\n"))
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
                call = (f"test_play.run_real({self.nav.can_interface!r}, on_feedback=show_joints, "
                        f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail)")
            else:
                robot_init = "import test_play\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
                call = f"test_play.run_sim(robot, speed={follow_speed!r})"
            self._start_sim_job(func, robot_init, call, mirror=use_real, stdin=use_real)
            return
        if func == "demo":   # demo.py (프로젝트 루트) — reset + XYZ(goto_xyz) 반복
            self._play_rail, self._play_wait = "idle", None
            if use_real:
                robot_init = (
                    "import demo\n"
                    "    def show_joints(q_deg):\n"
                    "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                    "        on_step()\n"
                    "    def show_rail(mm):\n"
                    "        s.d.qpos[0] = mm / 1000.0\n"
                    "        on_step(force=True)"
                )
                call = (f"demo.run_real({self.nav.can_interface!r}, on_feedback=show_joints, "
                        f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail, free=s.free)")
            else:
                robot_init = "import demo\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
                call = f"demo.run_sim(robot, speed={follow_speed!r}, free=s.free)"
            self._start_sim_job(func, robot_init, call, mirror=use_real, stdin=use_real)
            return
        if func in ("pack_cycle", "unload_cycle"):
            mode = func.split("_")[0]
            self._play_rail, self._play_wait = "idle", None
            if use_real:
                self._release_wrist_preview()   # 사이클 안의 align 이 손목 카메라를 직접 연다
                robot_init = (
                    "import cycle\n"
                    "    def show_joints(q_deg):\n"
                    "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                    "        on_step()\n"
                    "    def show_rail(mm):\n"
                    "        s.d.qpos[0] = mm / 1000.0\n"
                    "        on_step(force=True)"
                )
                call = (f"cycle.run_real({self.nav.can_interface!r}, {mode!r}, on_feedback=show_joints, "
                        f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail)")
            else:
                robot_init = "import cycle\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
                call = f"cycle.run_sim(robot, {mode!r}, speed={follow_speed!r})"
            self._start_sim_job(func, robot_init, call, mirror=use_real, stdin=use_real)
            return
        if "alignment" in func:
            call = f'skills.alignment(robot, "{func.split("_")[1]}", speed={follow_speed!r})'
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
            channel = self.nav.can_interface
            if func == "power_off":
                call = f"power_off_arm({channel!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r})"
            else:
                if func == "align":   # skills.align_real 이 손목 카메라를 직접 연다 → GUI 미리보기를 먼저 놓는다
                    self._release_wrist_preview()
                call = (f"run_real_skill({channel!r}, {func!r}, on_feedback=show_joints, "
                        f"speed_deg_s={speed_deg_s!r})")
        elif use_real:
            release_link(self.log_q)
            port = self.nav._arduino_port()
            robot_init = (
                f"robot = Robot.dual(s.m, s.d, "
                f"arduino_port={port!r}, can={self.nav.can_interface!r}, on_step=on_step)"
            )
        else:
            # align / alignment 는 손목 카메라로 마커를 본다
            robot_init = f"robot = Robot.sim(s.m, s.d, on_step=on_step, use_camera={'align' in func})"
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
        mirror_init = (f"from arm import JointMirror\nmirror = JointMirror({self.nav.can_interface!r})\n"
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
            "sys.path.insert(0, '.')\n"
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
        self._job_ok = False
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
        if self._job_kind not in self.BACKGROUND_JOBS:
            self._last_job = (self._job_kind, self._job_ok)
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
        ttk.Label(self.container, text="역할별 카메라를 고르세요 (번호가 바뀌어도 같은 카메라를 찾습니다). "
                                       "연결 / 연결 끊기는 상단 바의 wrist · overview 를 클릭.",
                  style="Muted.TLabel").pack(anchor="w", padx=14, pady=4)

        preview = ttk.Frame(self.container)
        preview.pack(fill="both", expand=True, padx=10, pady=4)
        self._build_camera_previews(preview)

        log_area = ttk.Frame(self.container)
        log_area.pack(fill="x")
        self.make_log(parent=log_area, height=5)

    def _build_camera_settings(self, parent):
        """카메라 선택 + ArUco 표시. 연결 / 연결 끊기는 상단 바의 wrist · overview 타일에서 한다."""
        self._preview_after = None
        self._preview_labels = {}
        self._preview_shown = {}       # role -> 마지막으로 그린 camera_latest 번호
        r = ttk.Frame(parent); r.pack(fill="x", padx=8, pady=6)
        # 카메라 선택: /dev/videoN 번호 대신 장치 이름으로 고른다 (USB 리셋 후 번호가 바뀌어도 유지)
        self._camera_combos = {}
        for role in self.nav.CAMERA_ROLES:
            ttk.Label(r, text=role).pack(side="left")
            combo = ttk.Combobox(r, state="readonly", width=22)
            combo.pack(side="left", padx=(4, 12))
            combo.bind("<<ComboboxSelected>>", lambda _e, role=role: self._camera_selected(role))
            self._camera_combos[role] = combo
        self._camera_refresh = ttk.Button(r, text="↻", width=3, command=self._refresh_camera_choices)
        self._camera_refresh.pack(side="left", padx=(0, 12))
        self._refresh_camera_choices()
        # ArUco 인식 표시 — 연결 중에도 켜고 끌 수 있다 (캡처 스레드는 nav._aruco_enabled 만 읽음)
        ttk.Checkbutton(r, text="ArUco 인식", variable=self.nav.camera_aruco).pack(side="left", padx=(12, 4))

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
        """wrist / overview 패널을 preview 프레임 안에 좌우로 grid 배치하고 화면 갱신을 시작."""
        preview.rowconfigure(0, weight=1)
        for column, role in enumerate(self.nav.CAMERA_ROLES):
            preview.columnconfigure(column, weight=1, uniform="camera")
            panel = ttk.LabelFrame(preview, text=role)
            panel.grid(row=0, column=column, sticky="nsew", padx=4)
            label = ttk.Label(panel, text="")
            label.place(relx=0.5, rely=0.5, anchor="center")
            self._preview_labels[role] = label
        try:
            from PIL import Image, ImageTk
        except ImportError as error:
            self.log_q.put(("err", f"카메라 미리보기 모듈을 불러올 수 없습니다: {error}\n"))
            return
        self._refresh_preview(Image, ImageTk)

    def _refresh_preview(self, Image, ImageTk):
        """Navigator 가 받은 최신 프레임을 그린다 (카메라 연결은 상단 바가 관리)."""
        self._preview_after = None
        for role, label in self._preview_labels.items():
            connected = self.nav.camera_connected(role)
            combo = self._camera_combos.get(role)
            if combo is not None:   # 연결 중에는 다른 카메라로 못 바꾸게
                combo.configure(state="disabled" if connected else "readonly")
            title = self.nav.camera_titles.get(role, role) if connected else role
            if label.master.cget("text") != title:
                label.master.config(text=title)
            if not connected:
                if self._preview_shown.get(role) != "off":
                    label.config(image="", text="연결 안 됨 · 상단 바에서 클릭해 연결")
                    label.image = None
                    self._preview_shown[role] = "off"
                continue
            seq, item = self.nav.camera_latest.get(role, (0, None))
            if seq == self._preview_shown.get(role):
                continue
            width = label.master.winfo_width() - 12
            height = label.master.winfo_height() - 30
            if width <= 0 or height <= 0:
                continue
            self._preview_shown[role] = seq
            if item is None or isinstance(item, str):
                label.config(image="", text=item or "")
                label.image = None
            else:
                image = Image.fromarray(item)
                scale = min(width / image.width, height / image.height)   # 작은 영상도 패널에 맞게 키운다
                image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
                label.image = ImageTk.PhotoImage(image, master=label)
                label.config(image=label.image, text="")
        self._preview_after = self.root.after(33, self._refresh_preview, Image, ImageTk)

    def destroy(self):
        # 카메라 연결은 그대로 둔다 (상단 바가 관리) — 화면 갱신만 멈춘다
        if self._preview_after is not None:
            self.root.after_cancel(self._preview_after)
        super().destroy()


class RailDevScreen(Screen):
    """rail 개발 — 아두이노에 직접 INIT / MOVE / H / SPEED / ACCEL. 연결은 LINK (Suction 화면과 공유)."""


    def build(self):
        self.root.title("개발자 — rail")
        self.header("rail 테스트", back_to=DeveloperMenuScreen)
        self._build_rail_controls(self.container)

        tests = (ttk.LabelFrame(self.container, text="테스트 (test.py rail 전체)"))
        tests.pack(fill="x", padx=10, pady=4)
        row = ttk.Frame(tests); row.pack(fill="x", padx=8, pady=6)
        ttk.Button(row, text="전체 테스트 (test.py rail)", width=24,
                   command=self._full).pack(side="left", padx=4)
        ttk.Button(row, text="■ Stop", width=10, style="Stop.TButton",
                   command=self.runner.stop).pack(side="left", padx=4)
        ttk.Label(row, text="※ 실행 시 GUI 연결 자동 해제", style="Muted.TLabel").pack(side="left", padx=8)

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

        ttk.Label(r2, text="SPEED (mm/s)").pack(side="left")
        self.speed_mm = tk.StringVar(value="300")
        e_speed = ttk.Entry(r2, textvariable=self.speed_mm, width=10)
        e_speed.pack(side="left", padx=(4, 4))
        e_speed.bind("<Return>", lambda _e: self._speed())
        ttk.Button(r2, text="SPEED 설정", width=12, command=self._speed).pack(side="left")

        r3 = ttk.Frame(ctl); r3.pack(fill="x", padx=8, pady=6)
        ttk.Label(r3, text="ACCEL (mm/s²)").pack(side="left")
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
        if v is None or not (math.isfinite(v) and v > 0):
            self.log_q.put(("err", f"SPEED 값은 0 보다 큰 숫자 (mm/s): "
                                   f"{self.speed_mm.get()!r}\n"))
            return
        self._send(f"SPEED {v:g}")

    def _accel(self):
        v = self._parse(self.accel_mm.get())
        if v is None or not (math.isfinite(v) and v > 0):
            self.log_q.put(("err", f"ACCEL 값은 0 보다 큰 숫자 (mm/s²): "
                                   f"{self.accel_mm.get()!r}\n"))
            return
        self._send(f"ACCEL {v:g}")

    def _full(self):
        release_link(self.log_q)
        argv = [sys.executable, "test.py", "rail", "--port", self.nav._arduino_port()]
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
        self._real_toggle_bar = self.header("통합 제어", back_to=DeveloperMenuScreen)   # 실물 연동 체크는 제목 옆에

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

        tabs = ttk.Notebook(controls)
        tabs.pack(fill="both", expand=True, padx=10, pady=4)
        for title, builder in (("Arm", self._build_arm_controls),
                               ("Rail", self._build_rail_controls),
                               ("Suction", self._build_suction_controls),
                               ("Keyboard", self._build_keyboard_controls),
                               ("XYZ", self._build_xyz_controls)):
            page = ttk.Frame(tabs)
            tabs.add(page, text=title)
            builder(page)

        log_panel = ttk.Frame(bottom)
        log_panel.grid(row=0, column=1, sticky="nsew")
        self.make_log(parent=log_panel, height=8).configure(width=40)

        self._show_sim_pose()

    # ---------- 데모 자동 시작 (메인 화면 '데모') ----------
    DEMO_CONNECT_TIMEOUT_S = 40.0    # 장치 연결 + CAN/MOVE_J 전환 대기 (CAN 활성화는 관리자 인증이 뜰 수 있다)
    DEMO_RESET_TIMEOUT_S = 120.0

    def demo_auto(self):
        """장치 모두 연결 → 실물 연동 체크 → reset (레일 0 + 팔 mv_pos) → 데모 (demo.py 실물).
        각 단계는 root.after 로 상태를 보며 넘어가고, 실패하면 로그에 남기고 멈춘다."""
        nav = self.nav
        say = lambda tag, text: self.log_q.put((tag, f"[데모] {text}\n"))
        if self._busy():
            say("warn", "실행 중인 동작을 먼저 정지하세요.")
            return
        # 1. 장치 연결 (꺼진 것만)
        for device in nav._all_targets():
            if not nav.device_on(device):
                nav.toggle_device(device)
        say("note", "장치 연결 중 (Arduino · PiPER · 카메라)…")
        started = time.monotonic()

        def ready():
            link = nav.can_link
            return LINK.connected and link.bus is not None and not link.mode_pending and link.mode_ready

        def wait_connected():
            if nav.current is not self:
                return
            if ready():
                say("done", "Arduino · PiPER 연결됨 → 실물 연동")
                self.use_real_call.set(True)          # 미러링 시작
                self.root.after(500, start_home)
            elif time.monotonic() - started > self.DEMO_CONNECT_TIMEOUT_S:
                say("err", "장치 연결이 안 돼 데모를 시작하지 않습니다 "
                           f"(Arduino {'OK' if LINK.connected else '안 됨'} · PiPER "
                           f"{'OK' if nav.can_link.bus is not None and not nav.can_link.mode_pending else '안 됨'}). "
                           "상단 바에서 연결 상태를 확인한 뒤 ▶ 데모를 누르세요.")
            else:
                self.root.after(200, wait_connected)

        # 2. reset
        def start_home():
            if nav.current is not self:
                return
            if self._busy():
                self.root.after(200, start_home)
                return
            say("note", "reset (레일 0 + 팔 mv_pos)…")
            self._call("reset")
            if self._job_kind != "reset" or not self.runner.is_running():
                say("err", "reset 을 시작하지 못해 데모를 멈춥니다 (위 메시지 참고).")
                return
            self.root.after(300, wait_home, time.monotonic())

        def wait_home(t0):
            if nav.current is not self:
                return
            if self._job_kind == "reset" and self.runner.is_running():
                if time.monotonic() - t0 > self.DEMO_RESET_TIMEOUT_S:
                    say("err", "reset 이 끝나지 않아 데모를 멈춥니다.")
                    return
                self.root.after(200, wait_home, t0)
                return
            if self._last_job != ("reset", True):
                say("err", "reset 이 정상으로 끝나지 않아 데모를 시작하지 않습니다.")
                return
            say("done", "reset 완료 → 데모 시작")
            self.root.after(300, start_demo)

        # 3. 데모
        def start_demo():
            if nav.current is not self:
                return
            if self._busy():
                self.root.after(200, start_demo)
                return
            self._call("demo")

        self.root.after(200, wait_connected)

    # ---------- XYZ 모드 (좌표 → 5제약 IK → 레일 + 팔) ----------
    # 계획: modules/arm/ik/xyz/planner.py · 실행: manager/goto_xyz.py · 실물 보정값: modules/arm/ik/xyz/calib.json
    def _build_xyz_controls(self, parent):
        frame = ttk.LabelFrame(parent, text="XYZ 모드 (접촉면 월드 좌표 → 레일 + 팔)")
        frame.pack(fill="x", padx=10, pady=4)
        r1 = ttk.Frame(frame); r1.pack(fill="x", padx=8, pady=(6, 2))
        self.xyz_vars = {}
        for name, default in (("X", "1095"), ("Y", "130"), ("Z", "120")):
            ttk.Label(r1, text=f"{name} (mm)").pack(side="left", padx=(0 if name == "X" else 12, 4))
            var = tk.StringVar(value=default)
            self.xyz_vars[name] = var
            entry = ttk.Entry(r1, textvariable=var, width=7)
            entry.pack(side="left")
            entry.bind("<Return>", lambda _e: self._goto_xyz())
        ttk.Button(r1, text="▶ 이동", width=10, style="Accent.TButton", command=self._goto_xyz).pack(side="left", padx=(16, 4))
        ttk.Button(r1, text="■ 중지", width=10, style="Stop.TButton", command=self._stop_call).pack(side="left", padx=4)
        ttk.Button(r1, text="reset", width=10,   # skills.reset = 팔 mv_pos + 레일 0 (실물은 아두이노 연결 필요)
                   command=lambda: self._call("reset")).pack(side="left", padx=(12, 4))
        # 팔 속도 — Arm 탭의 '팔 속도 (deg/s)' 와 같은 변수 (한쪽을 고치면 다른 쪽도 바뀐다)
        r2 = ttk.Frame(frame); r2.pack(fill="x", padx=8, pady=(0, 2))
        ttk.Label(r2, text="팔 속도 (deg/s)").pack(side="left", padx=(0, 4))
        speed_entry = ttk.Entry(r2, textvariable=self.arm_speed, width=6)
        speed_entry.pack(side="left")
        speed_entry.bind("<Return>", lambda _e: self._goto_xyz())
        ttk.Label(r2, text=f"(0 < v ≤ {ARM_MAX_SPEED_DEG_S:g} · 실물은 관절 최대 속도, 시뮬은 같은 값을 follow 배율로 환산 · "
                           "Arm 탭 값과 연동)", style="Muted.TLabel").pack(side="left", padx=(4, 0))
        ttk.Label(frame, style="Muted.TLabel", wraplength=760, justify="left", text=(
            "X 레일 방향 (투입 쪽 0 → 안쪽 +) · Y 폭 · Z 바닥판 위 높이. 점 = 흡착컵 접촉면, 공구축은 +X (면 수직, roll 0) 고정. "
            "레일 위치는 IK 해에서 역산되고 점마다 다르다 (0 ~ 1000 mm 밖이면 해 없음). "
            "실물/시뮬은 Arm 탭 '실물 연동' 체크. "
            "실물: 팔이 mv_pos 근처여야 하고 (아니면 거부), 레일 INIT · 아두이노 연결 필요. "
            "순서: 계획 → 시뮬 충돌 검사 → 레일 MOVE (DONE 대기) → pre-place (접촉면 −40 mm) → 5 mm 씩 삽입. "
            "돌아오기는 reset (팔 mv_pos + 레일 0 동시). 시뮬은 MuJoCo 모델값, 실물은 modules/arm/ik/xyz/calib.json 보정값을 쓴다."
        )).pack(anchor="w", padx=8, pady=(0, 6))

    def _goto_xyz(self):
        if self._busy():
            self.log_q.put(("warn", "실행 중인 동작을 먼저 정지한 뒤 XYZ 이동을 시작하세요.\n"))
            return
        try:
            X, Y, Z = (float(self.xyz_vars[k].get()) for k in ("X", "Y", "Z"))
        except ValueError:
            self.log_q.put(("err", "[xyz] X, Y, Z 는 mm 숫자여야 합니다.\n"))
            return
        try:
            speed_deg_s = float(self.arm_speed.get())
        except ValueError:
            speed_deg_s = math.nan
        if not (0 < speed_deg_s <= ARM_MAX_SPEED_DEG_S):
            self.log_q.put(("err", f"팔 속도는 0 초과 {ARM_MAX_SPEED_DEG_S:g} deg/s 이하 숫자여야 합니다: "
                                   f"{self.arm_speed.get()!r}\n"))
            return
        follow_speed = speed_deg_s / math.degrees(0.03 / 0.02)
        use_real = self.use_real_call.get()
        if use_real and not LINK.connected:
            self.log_q.put(("err", "[xyz] 실물 이동은 레일도 움직입니다 · 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"))
            return
        if use_real and self.nav.can_link.mode_pending:
            self.log_q.put(("warn", "CAN/MOVE_J 전환 결과를 확인한 뒤 XYZ 이동을 실행하세요.\n"))
            return
        self._stop_mirror()
        self._rail_reset_job = False
        self._play_rail, self._play_wait = "idle", None
        if use_real:
            robot_init = (
                "import goto_xyz\n"
                "    def show_joints(q_deg):\n"
                "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                "        on_step()\n"
                "    def show_rail(mm):\n"
                "        s.d.qpos[0] = mm / 1000.0\n"
                "        on_step(force=True)"
            )
            call = (f"goto_xyz.run_real_gui({self.nav.can_interface!r}, {X!r}, {Y!r}, {Z!r}, on_feedback=show_joints, "
                    f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail, free=s.free)")
        else:
            robot_init = "import goto_xyz\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
            call = f"goto_xyz.run_sim(robot, {X!r}, {Y!r}, {Z!r}, speed={follow_speed!r}, free=s.free)"
        self.log_q.put(("note", f"[xyz] {'실물' if use_real else '시뮬'} 이동 → X {X:g} Y {Y:g} Z {Z:g} mm\n"))
        self._start_sim_job("goto_xyz", robot_init, call, mirror=use_real, stdin=use_real)

    # ---------- 키보드 모드 ----------
    KB_STEPS_DEG = (0.1, 0.5, 1.0, 2.0, 5.0)
    KB_HELP = ("1~6 관절 선택 · ←/→ 선택 관절 감소/증가 (움직이는 중 반대 키 = 정지) · [ / ] step 감소/증가 · "
               "0 모든 관절 0° · ↑/↓ 레일 +/− (Ctrl+↑/↓ 는 작은 step, 이동 중 반대 키 = 정지, INIT 불필요) · "
               "p 레일 목표 위치로 · o 레일 원점(0 mm)으로 한 번에 이동 · q 흡착 ON/OFF · Esc 전체 정지 · "
               "Enter 현재 관절값(actual)을 modules/arm/storage.json 에 한 행 추가 · "
               "Shift 지금 wrist 카메라에 보이는 마커를 align 목표로 저장 (실물 모드, modules/camera/target_marker.json) · "
               "Ctrl 누른 채 Shift 컵을 마커에 댄 지금 자세를 align 접촉 자세로 저장 (상자를 옮기지 않은 채로)")
    KB_TARGET_MARKER = ROOT / "modules" / "camera" / "target_marker.json"   # skills.TARGET_MARKER 와 같은 파일
    KB_STORAGE = ROOT / "modules" / "arm" / "storage.json"   # [[j1..j6 deg], ...] — Enter 를 누른 순서대로

    def _build_keyboard_controls(self, parent):
        self._kb_active = False
        self._kb_joint = 0
        self._kb_step = self.KB_STEPS_DEG.index(1.0)
        self._kb_rail_dir = 0          # 레일 이동 중 방향 (+1/-1), 0 = 정지
        self._kb_rail_since = 0.0
        self._kb_rail_mm = None        # 아두이노 "POSITION: x mm" 응답으로 갱신 (None = 모름 / INIT 전)
        self._kb_suction = None        # 아두이노 응답으로 갱신 (None = 모름)
        self._kb_actual = None         # 마지막 "[KB] actual=" 관절 실측값 [deg] (None = 아직 못 받음)
        self.kb_status = tk.StringVar()
        self.kb_joints = tk.StringVar(value="goal  -\nactual -")

        frame = ttk.LabelFrame(parent, text="키보드 모드 (팔 · 레일 · 흡착)")
        frame.pack(fill="x", padx=10, pady=4)
        r1 = ttk.Frame(frame); r1.pack(fill="x", padx=8, pady=6)
        self.kb_button = ttk.Button(r1, text="키보드 모드 시작", width=18, style="Accent.TButton", command=self._toggle_keyboard)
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
                  style="Muted.TLabel").pack(side="left", padx=12)

        # 키 입력을 받는 영역 — 모드 시작 시 여기로 포커스 (입력칸에 쓰는 키와 겹치지 않게)
        self.kb_pad = tk.Frame(frame, takefocus=1, highlightthickness=2, highlightcolor=COLOR_OK,
                               highlightbackground="#d0d0d0")
        self.kb_pad.pack(fill="x", padx=8, pady=(0, 6))
        self.kb_pad.bind("<Button-1>", lambda _e: self.kb_pad.focus_set())
        ttk.Label(self.kb_pad, textvariable=self.kb_status, font=(MONO_FONT, 11)).pack(anchor="w", padx=6, pady=(4, 0))
        ttk.Label(self.kb_pad, textvariable=self.kb_joints, font=(MONO_FONT, 10)).pack(anchor="w", padx=6)
        ttk.Label(self.kb_pad, text=self.KB_HELP, style="Muted.TLabel", wraplength=760,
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
            call = f"run_keyboard({self.nav.can_interface!r}, on_feedback=show_joints, speed_deg_s={speed!r})"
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
        self._kb_real = use_real
        self._kb_actual = None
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
        elif key in ("Return", "KP_Enter"):
            self._kb_save_pose()
        elif key in ("Shift_L", "Shift_R"):
            if event.state & 0x0004:   # Ctrl 누른 채
                self._kb_save_contact_pose()
            else:
                self._kb_save_target_marker()
        elif key == "Escape":
            self.runner.send_line("HOLD")
            if LINK.connected and self._kb_rail_dir:
                LINK.send("STOP")
        else:
            return
        self._kb_update_status()
        return "break"      # 노트북 탭 전환 등 기본 키 동작 막기

    def _kb_save_pose(self):
        """Enter: 현재 관절 실측값을 storage.json 끝에 한 행 추가 (자세 시퀀스 기록용)."""
        if self._kb_actual is None:
            self.log_q.put(("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"))
            return
        path = self.KB_STORAGE
        try:
            rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            if not isinstance(rows, list):
                raise ValueError("최상위가 배열이 아님")
            rows.append(list(self._kb_actual))
            # 한 행 = 한 줄 (사람이 읽고 고치기 쉽게)
            path.write_text("[\n" + ",\n".join(" " + json.dumps(row) for row in rows) + "\n]\n",
                            encoding="utf-8")
        except (OSError, ValueError) as error:
            self.log_q.put(("err", f"[키보드] {path.name} 저장 실패 · {error}\n"))
            return
        text = " ".join(f"{v:7.1f}" for v in self._kb_actual)
        self.log_q.put(("done", f"[키보드] 저장 #{len(rows)} → {path.name}: {text}\n"))

    def _kb_save_target_marker(self):
        """Shift: 지금 wrist 카메라에 보이는 마커 (코너 픽셀) 와 관절 실측값을 align 목표로 저장 (덮어씀)."""
        if not self._kb_real:   # 시뮬 관절각과 실물 카메라 영상은 짝이 안 맞는다
            self.log_q.put(("warn", "[키보드] 목표 마커 저장은 실물 모드에서만 됩니다.\n"))
            return
        if self._kb_actual is None:
            self.log_q.put(("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"))
            return
        found, w, h, seen = self.nav.camera_markers.get("wrist", ({}, 0, 0, 0.0))
        if not found or time.monotonic() - seen > 0.5:
            self.log_q.put(("warn", "[키보드] wrist 카메라에 마커가 안 보여 저장하지 않았습니다 "
                                    "(wrist 연결 · ArUco 표시 켜기 · 마커가 화면에 있는지 확인).\n"))
            return
        # 화면에서 가장 크게 보이는 마커 하나
        marker_id, corners = max(found.items(), key=lambda kv: math.dist(kv[1][0], kv[1][2]))
        path = self.KB_TARGET_MARKER
        try:
            path.write_text(json.dumps({"id": marker_id, "corners_px": corners.round(2).tolist(),
                                        "image_size": [w, h], "q_deg": list(self._kb_actual)}, indent=1) + "\n",
                            encoding="utf-8")
        except OSError as error:
            self.log_q.put(("err", f"[키보드] {path.name} 저장 실패 · {error}\n"))
            return
        self.log_q.put(("done", f"[키보드] 목표 마커 저장 → {path.name}: ID{marker_id} · {w}x{h} · "
                                f"대각선 {math.dist(corners[0], corners[2]):.0f}px · 접촉 자세는 다시 저장해야 합니다 "
                                "(상자를 그대로 두고 컵을 마커에 댄 뒤 Ctrl+Shift)\n"))

    def _kb_save_contact_pose(self):
        """Ctrl+Shift: 컵을 마커에 댄 지금 관절 실측값을 align 접촉 자세로 target_marker.json 에 추가.
        목표 마커 (Shift) 를 저장한 뒤 상자를 옮기지 않은 채로 저장해야 둘의 관계가 맞는다."""
        if not self._kb_real:
            self.log_q.put(("warn", "[키보드] 접촉 자세 저장은 실물 모드에서만 됩니다.\n"))
            return
        if self._kb_actual is None:
            self.log_q.put(("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"))
            return
        path = self.KB_TARGET_MARKER
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["contact_q_deg"] = list(self._kb_actual)
            path.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
        except (OSError, ValueError) as error:
            self.log_q.put(("err", f"[키보드] 접촉 자세 저장 실패 — 먼저 Shift 로 목표 마커를 저장하세요 · {error}\n"))
            return
        text = " ".join(f"{v:7.1f}" for v in self._kb_actual)
        self.log_q.put(("done", f"[키보드] 접촉 자세 저장 → {path.name}: {text}\n"))

    def _kb_rail(self, direction, fine=False):
        """레일 이동. INIT 으로 위치를 알면 Rail 탭 MOVE 처럼 'MOVE 현재±step' (0~1000 mm 로 제한).
        위치를 모르면(INIT 전) 펌웨어 JOG 상대 이동 — JOG 가 들어간 펌웨어를 올린 경우에만 동작."""
        if not LINK.connected:
            self.log_q.put(("warn", "[키보드] 레일: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"))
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
            self.log_q.put(("warn", "[키보드] 레일: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"))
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
            self.log_q.put(("warn", "[키보드] 흡착: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"))
            return
        LINK.send("OFF" if self._kb_suction else "ON")

    def on_output(self, text: str):
        line = text.strip()
        if line.startswith("[KB] "):   # 팔 조작 상태 — 로그 대신 키보드 탭에 표시
            try:
                goal, actual = (part.split("=", 1)[1] for part in line[5:].split())
                fmt = lambda values: " ".join(f"{float(v):7.1f}" for v in values.split(","))
                self._kb_actual = [float(v) for v in actual.split(",")]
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
    _apply_theme(root)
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
