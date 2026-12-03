"""장치 연결 상태 관리 — Arduino(시리얼) · PiPER(CAN) · 카메라 2 대.

GUI 프레임워크와 무관. 상태 문자열은 tick() 이 돌려주고, 로그는 log(tag, text) 콜백으로 보낸다.
카메라 프레임은 latest[role] = (번호, RGB ndarray | 상태 문자열 | None) 로 쌓이고 화면이 그려 간다.
"""
from __future__ import annotations

import glob
import itertools
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from modules.arm.can_link import CanInterfaceDown, FEEDBACK_IDS, PiperCanLink
from modules.camera.using import devices as camdev

from app.core.serial_link import LINK
from app.paths import IS_MAC, ROOT

DEVICES = ("arduino", "piper", "wrist", "overview")
CAMERA_ROLES = ("wrist", "overview")


def arduino_port() -> str:
    """마지막으로 쓴 포트가 있으면 그대로, 없으면 연결된 아두이노 포트를 찾는다."""
    if Path(LINK.port).exists():
        return LINK.port
    patterns = ("/dev/tty.usbmodem*", "/dev/cu.usbmodem*") if IS_MAC else ("/dev/ttyACM*", "/dev/ttyUSB*")
    for pattern in patterns:
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    return LINK.port


class DeviceManager:
    DEVICES = DEVICES
    CAMERA_ROLES = CAMERA_ROLES

    def __init__(self, log):
        self.log = log                        # log(tag, text)
        # PiPER CAN
        self.can_interface = "can0"
        self.can_link = PiperCanLink()
        self.can_feedback = set()
        self._can_activation = None       # (Popen, 터미널 명령) — pkexec 로 can0 올리는 중
        self._can_connected_at = 0.0
        self._can_reported = {}
        # 카메라 — /dev/videoN 번호가 아니라 장치 키로 고른다 (modules/camera/camera_config.json 에 저장)
        cams = camdev.list_cameras()
        self.camera_devices: dict[str, str] = {
            role: (camdev.saved_key(role) if camdev.saved_key(role) is not None
                   else camdev.default_key(role, cams))
            for role in CAMERA_ROLES
        }
        self.camera_frames = {}        # role -> 마지막 프레임 받은 시각
        self.camera_markers = {}       # role -> ({ID: 코너 픽셀}, w, h, 시각)
        self.camera_latest = {}        # role -> (번호, RGB 프레임 | 상태 문자열 | None)
        self.camera_titles = {}        # role -> 패널 제목
        self._camera_workers = {}      # role -> (stop Event, Thread)
        self._camera_seq = itertools.count(1)
        self._camera_list = (0.0, cams)
        self.aruco_enabled = True

    # ---------- 상태 질의 ----------
    def device_on(self, device: str) -> bool:
        """연결됐거나 연결 중인지 (클릭하면 끊기는 상태)."""
        if device == "arduino":
            return LINK.connected or LINK.connecting
        if device == "piper":
            link = self.can_link
            return link.bus is not None or link.want_connected or self._can_activation is not None
        return self.camera_connected(device)

    def all_targets(self):
        """'모두' 버튼이 다루는 장치 — 카메라를 고르지 않은 역할은 뺀다."""
        return [d for d in DEVICES if d not in CAMERA_ROLES or self.camera_devices[d]]

    def all_on(self) -> bool:
        return all(self.device_on(d) for d in self.all_targets())

    def toggle_all(self):
        targets = self.all_targets()
        if all(self.device_on(d) for d in targets):
            for device in targets:
                self.toggle_device(device)
        else:
            for device in targets:
                if not self.device_on(device):
                    self.toggle_device(device)

    def toggle_device(self, device: str):
        if device == "arduino":
            self._toggle_arduino()
        elif device == "piper":
            self._toggle_piper()
        else:
            self._toggle_camera(device)

    # ---------- Arduino ----------
    def _toggle_arduino(self):
        if LINK.connecting:
            return
        if LINK.connected:
            LINK.disconnect()
            return
        port = arduino_port()
        self.log("note", f"[Arduino] {port} 연결 중… (아두이노 리셋 대기 2 s)\n")
        LINK.connect(port, lambda ok: None)   # INIT 하지 않음 — 위치는 LINK 가 저장값으로 복원

    # ---------- PiPER CAN ----------
    def _toggle_piper(self):
        interface, link = self.can_interface, self.can_link
        if self._can_activation is not None:
            return
        if link.bus is not None or link.want_connected:
            link.disconnect()
            self.can_feedback.clear()
            self._can_reported.clear()
            self.log("note", f"[{interface}] PiPER CAN 피드백 연결을 끊었습니다.\n")
            return
        try:
            self._open_can()
        except CanInterfaceDown:
            self._activate_can()
        except (OSError, ImportError) as error:
            self.log("err", f"PiPER CAN 연결 실패 · {error}\n")

    def _open_can(self):
        self.can_link.connect(self.can_interface)
        self._can_connected_at = time.monotonic()
        self._can_reported.clear()

    def _activate_can(self):
        interface = self.can_interface
        pkexec, ip = shutil.which("pkexec"), shutil.which("ip")
        command = ["ip", "link", "set", interface, "up", "type", "can", "bitrate", "1000000"]
        if not pkexec or not ip:
            self.log("err", f"PiPER CAN 연결 실패 · 터미널에서 {shlex.join(['sudo', *command])} "
                            "실행 후 다시 클릭하세요.\n")
            return
        try:
            process = subprocess.Popen([pkexec, ip, *command[1:]], stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, text=True)
        except OSError as error:
            self.log("err", f"PiPER CAN 연결 실패 · {error}\n")
            return
        self._can_activation = (process, command)
        self.log("note", f"[{interface}] 비활성 상태 · 관리자 인증 후 활성화합니다.\n")

    def _poll_can_activation(self):
        process, command = self._can_activation
        if process.poll() is None:
            return
        self._can_activation = None
        _, error = process.communicate()
        if process.returncode:
            reason = error.strip() or f"{self.can_interface} 활성화 실패 (코드 {process.returncode})"
            self.log("err", f"PiPER CAN 연결 실패 · {reason}\n터미널 명령 · {shlex.join(['sudo', *command])}\n")
            return
        try:
            self._open_can()
        except (OSError, ImportError) as error:
            self.log("err", f"PiPER CAN 연결 실패 · {error}\n")

    # ---------- 카메라 ----------
    def camera_connected(self, role: str) -> bool:
        worker = self._camera_workers.get(role)
        return worker is not None and worker[1].is_alive()

    def _camera_put(self, role, item):
        self.camera_latest[role] = (next(self._camera_seq), item)

    def _toggle_camera(self, role: str):
        if self.camera_connected(role):
            self.stop_camera(role)
            self.log("note", f"[{role}] 카메라 연결을 끊었습니다.\n")
            return
        key = self.camera_devices[role]
        if not key:
            self.log("err", f"[{role}] 쓸 카메라를 먼저 고르세요 (통합 제어 화면의 카메라 선택).\n")
            return
        other = next(r for r in CAMERA_ROLES if r != role)
        if self.camera_connected(other) and self.camera_devices[other] == key:
            self.log("err", f"[{role}] {other} 와 같은 카메라입니다 · 서로 다른 카메라를 고르세요.\n")
            return
        try:
            import cv2
        except ImportError as error:
            self.log("err", f"카메라 모듈을 불러올 수 없습니다: {error}\n")
            return
        try:
            camdev.save_key(role, key)
        except OSError as error:
            self.log("warn", f"카메라 선택 저장 실패: {error}\n")
        stop = threading.Event()
        self._camera_put(role, "연결 중…")
        self.camera_titles.pop(role, None)
        worker = threading.Thread(target=self._capture_camera, args=(cv2, role, key, stop), daemon=True)
        self._camera_workers[role] = (stop, worker)
        worker.start()

    def stop_camera(self, role: str, join: float | None = None):
        worker = self._camera_workers.pop(role, None)
        if worker is not None:
            worker[0].set()
            if join:
                worker[1].join(join)
        self.camera_frames.pop(role, None)
        self.camera_markers.pop(role, None)
        self.camera_titles.pop(role, None)
        self._camera_put(role, None)

    def _capture_camera(self, cv2, role, key, stop):
        """장치 키로 카메라를 찾아 연다. 끊기면 놓아 주고, 다시 나타나면 자동 재연결."""
        try:
            sys.path.insert(0, str(ROOT / "modules" / "camera" / "using"))
            from preview import PreviewAnnotator
            annotator = PreviewAnnotator(role)
        except Exception as error:
            annotator = None
            self.log("warn", f"{role}: ArUco 표시를 켤 수 없어 영상만 표시합니다 · {error}\n")
        name = key.split("|")[0]
        capture, lost = None, False
        try:
            while not stop.is_set():
                dev = camdev.resolve(key)
                if dev is not None:
                    capture = camdev.open_capture(cv2, dev, camdev.capture_size(role))
                if capture is None:
                    if not lost:
                        self.log("err", f"{role} ({name}): 영상 장치를 열 수 없습니다. "
                                        "연결되면 자동으로 다시 엽니다.\n")
                        self._camera_put(role, "장치 없음 · 연결 대기 중…")
                        lost = True
                    stop.wait(1.0)
                    continue
                self.camera_titles[role] = f"{role} · {dev.label} · {dev.node}"
                opened_at, reconnected = time.monotonic(), lost
                if lost:
                    self.log("note", f"{role}: {dev.label} 다시 연결됨 ({dev.node})\n")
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
                    if annotator is not None and self.aruco_enabled:
                        markers = annotator.annotate(frame)
                        self.camera_markers[role] = (annotator.found, frame.shape[1], frame.shape[0],
                                                     time.monotonic())
                        while annotator.notes:
                            self.log("warn", f"[{annotator.notes.pop(0)}]\n")
                        ids = sorted(m["id"] for m in markers)
                        pending_n = pending_n + 1 if ids == pending_ids else 1
                        pending_ids = ids
                        if pending_n == 5 and ids != logged_ids:
                            text = ", ".join(f"ID{m['id']} {m['dist_m']:.2f}m {m['frame']}("
                                             + ", ".join(f"{v:+.3f}" for v in m["xyz"]) + ")"
                                             for m in sorted(markers, key=lambda m: m["id"]))
                            self.log("note", f"[{role}] ArUco {text or '없음'}\n")
                            logged_ids = ids
                    else:
                        logged_ids, pending_ids, pending_n = None, None, 0
                        self.camera_markers.pop(role, None)
                    self.camera_frames[role] = time.monotonic()
                    if role == "wrist":   # 표시만 상하·좌우 반전 (= 180° 회전) — 마커 인식·가르치기(camera_markers)·align 은 원본 영상 기준 그대로
                        frame = cv2.flip(frame, -1)
                    self._camera_put(role, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                capture.release()
                capture = None
                if not stop.is_set() and reconnected and time.monotonic() - opened_at < 15:
                    self._camera_put(role, "영상 중단 · USB 연결 확인")
                    self.log("err", f"{role} ({dev.label}): 다시 연결한 직후 또 끊겨 재연결을 중단합니다. "
                                    "카메라를 PC USB 포트에 직접 꽂은 뒤 상단 바에서 다시 연결하세요.\n")
                    return
                if not stop.is_set():
                    self.log("warn", f"{role} ({dev.node}): 영상이 끊겼습니다 (USB 연결·대역폭 확인). "
                                     "다시 연결을 시도합니다.\n")
                    self._camera_put(role, "연결 끊김 · 재연결 중…")
                    lost = True
                    stop.wait(1.0)
        except cv2.error as error:
            if not stop.is_set():
                self._camera_put(role, "영상 없음 · 로그 확인")
                self.log("err", f"{role} ({name}): {error}\n")
        finally:
            if capture is not None:
                capture.release()

    def camera_list(self, max_age: float = 1.0):
        """연결된 카메라 목록 (max_age 초 캐시)."""
        now = time.monotonic()
        if now - self._camera_list[0] > max_age:
            self._camera_list = (now, camdev.list_cameras())
        return self._camera_list[1]

    # ---------- 주기 상태 (100 ms) ----------
    def tick(self) -> dict[str, tuple[str, str, bool]]:
        """device -> (이름, 상태 문구, 연결 완료 여부)."""
        now = time.monotonic()
        if LINK.connected:
            arduino = (f"Arduino ({Path(LINK.port).name})", "연결 완료", True)
        else:
            arduino = ("Arduino", "연결 중…" if LINK.connecting else "연결 안 됨", False)
        statuses = {"arduino": arduino, "piper": self._piper_status(now)}

        cams = self.camera_list()
        for role, key in self.camera_devices.items():
            dev = camdev.resolve(key, cams) if key else None
            name = role if dev is None else f"{role} ({dev.label})"
            if self.camera_connected(role):
                receiving = now - self.camera_frames.get(role, 0) < 1
                statuses[role] = (name, "영상 수신 중" if receiving else "연결 중…", receiving)
            elif not key:
                statuses[role] = (role, "카메라 미선택", False)
            else:
                statuses[role] = (name, "연결 안 됨" if dev is not None else "장치 없음", False)
        return statuses

    def _piper_status(self, now):
        name, link = self.can_interface, self.can_link
        title = f"PiPER ({name})"
        if self._can_activation is not None:
            self._poll_can_activation()
            if self._can_activation is not None:
                return title, "활성화 중 · 관리자 인증 대기", False
        received = set()
        if link.bus is not None or link.want_connected:
            try:
                received = link.poll()
            except OSError as error:
                link.disconnect()
                link.events.append(("err", f"[{name}] PiPER CAN 수신 오류 · {error}\n"))
        events, link.events = link.events, []
        for event in events:
            self.log(*event)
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
            self.log("warn", f"[{name}] 진단 · {diagnosis}\n")
        reported["diagnosis"] = diagnosis
        if ready and reported.get("ready") is not True:
            self.log("done", f"[{name}] PiPER 연결 완료 (상태·관절 피드백 확인).\n")
        elif not ready and reported.get("ready") is True:
            self.log("warn", f"[{name}] PiPER 피드백이 끊겼습니다.\n")
        reported["ready"] = ready
        mode = (("done", f"[{name}] CAN/MOVE_J 모드 확인.\n") if link.mode_ready else
                ("err", f"[{name}] {link.mode_error}\n") if link.mode_error else None)
        if mode is not None and mode != reported.get("mode"):
            self.log(*mode)
        reported["mode"] = mode
        return title, state, ready and link.mode_ready

    def close(self):
        for role in list(self._camera_workers):
            self.stop_camera(role)
        if self._can_activation is not None:
            self._can_activation[0].terminate()
        self.can_link.disconnect()
