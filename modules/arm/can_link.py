"""PiPER feedback and connection-time mode selection over Linux SocketCAN."""

import json
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, time

from .arm import MOTION_LOCK, can_move_j_ready, move_j_mode_payload


ARM_STATUS_ID = 0x2A1
FEEDBACK_IDS = (ARM_STATUS_ID, 0x2A5, 0x2A6, 0x2A7)


class CanInterfaceDown(OSError):
    pass


class PiperCanLink:
    RECONNECT_PERIOD = 1.0   # 자동 재연결 시도 간격 (s)
    DIAGNOSE_PERIOD = 1.0    # 피드백 없을 때 원인 진단 간격 (s)

    def __init__(self):
        self.bus = None
        self.received = {}
        self.status = None
        self.mode_error = None
        self._mode_deadline = None
        self._mode_sent = False
        # 자동 재연결: 사용자가 '연결'을 눌렀고 아직 '연결 끊기'를 누르지 않은 상태
        self.interface = None
        self.want_connected = False
        self._ifindex = None
        self._next_reconnect = 0.0
        self._status_fresh = False
        # 원인 진단 (피드백이 없을 때만 갱신)
        self.diagnosis = None
        self._next_diagnose = 0.0
        self._rx_sample = None    # (monotonic, rx_packets, bus_error)
        # GUI 로그로 보낼 이벤트 [(level, text)] — Navigator 가 비운다
        self.events = []

    @property
    def mode_pending(self):
        return self._mode_deadline is not None

    @property
    def mode_ready(self):
        return (self.status is not None
                and monotonic() - self.received[ARM_STATUS_ID] < .75
                and can_move_j_ready(self.status))

    def connect(self, interface):
        if not sys.platform.startswith("linux"):
            raise OSError("PiPER CAN 연결은 Linux SocketCAN에서 지원합니다.")
        ifindex = socket.if_nametoindex(interface)
        flags = Path("/sys/class/net", interface, "flags").read_text()
        if not int(flags, 16) & 1:  # Linux IFF_UP
            raise CanInterfaceDown(f"{interface} 인터페이스가 내려가 있습니다.")

        import can

        filters = [{"can_id": ident, "can_mask": 0x7FF, "extended": False} for ident in FEEDBACK_IDS]
        try:
            self.bus = can.Bus(interface="socketcan", channel=interface, can_filters=filters)
        except can.CanError as error:
            raise OSError(str(error)) from error
        self.interface = interface
        self.want_connected = True
        self._ifindex = ifindex
        self.received.clear()
        self.status = None
        self._status_fresh = False
        self.diagnosis = None
        self._rx_sample = None
        self._next_diagnose = monotonic() + 1.5
        self._restart_mode()

    def _restart_mode(self):
        self.mode_error = None
        self._mode_sent = False
        self._mode_deadline = monotonic() + 2

    def poll(self):
        """Read queued feedback without blocking Tk and return the fresh IDs.

        USB 재연결(인터페이스 재생성)·어댑터 분리·수신 오류는 예외 대신 자동 재연결로 처리한다.
        """
        import can

        now, wall_now = monotonic(), time()
        if self.bus is None:
            if self.want_connected:
                self._try_reconnect(now)
            if self.bus is None:
                return set()
        try:
            ifindex = socket.if_nametoindex(self.interface)
        except OSError:
            ifindex = None
        if ifindex != self._ifindex:
            reason = ("CAN 어댑터가 사라졌습니다 (USB 분리)" if ifindex is None
                      else "CAN 어댑터가 다시 연결됐습니다 (USB 재연결)")
            self._drop(f"{reason} · 자동 재연결을 시도합니다.")
            self._try_reconnect(now)
            return set()
        for _ in range(512):
            try:
                message = self.bus.recv(timeout=0)
            except (can.CanError, OSError) as error:
                self._drop(f"CAN 수신 오류 ({error}) · 자동 재연결을 시도합니다.")
                return set()
            if message is None:
                break
            if (message.arbitration_id in FEEDBACK_IDS and len(message.data) == 8
                    and not message.is_error_frame and not message.is_extended_id and not message.is_remote_frame):
                age = max(0, wall_now - message.timestamp) if message.timestamp > 0 else 0
                self.received[message.arbitration_id] = now - age
                if message.arbitration_id == ARM_STATUS_ID:
                    self.status = bytes(message.data)
        status_fresh = now - self.received.get(ARM_STATUS_ID, float("-inf")) < .75
        if status_fresh and not self._status_fresh and not self.mode_ready and not self.mode_pending:
            # 피드백이 끊겼다 돌아옴 (팔 전원 재투입 등) → CAN/MOVE_J 전환 다시 시도
            self.events.append(("note", f"[{self.interface}] PiPER 상태 피드백 복구 · CAN/MOVE_J 전환 재시도\n"))
            self._restart_mode()
        self._status_fresh = status_fresh
        self._update_mode(now)
        fresh = {ident for ident, received_at in self.received.items() if now - received_at < .75}
        if len(fresh) == len(FEEDBACK_IDS):
            self.diagnosis = None
            self._rx_sample = None
        elif now >= self._next_diagnose:
            self._next_diagnose = now + self.DIAGNOSE_PERIOD
            self.diagnosis = self._diagnose(now, fresh)
        return fresh

    # ---------- 자동 재연결 ----------
    def _drop(self, message):
        """소켓만 닫고 want_connected 는 유지 → poll() 이 주기적으로 재연결."""
        bus, self.bus = self.bus, None
        self.received.clear()
        self.status = None
        self._status_fresh = False
        self._mode_deadline = None
        self._next_reconnect = 0.0
        self.events.append(("warn", f"[{self.interface}] {message}\n"))
        if bus is not None:
            try:
                bus.shutdown()
            except Exception:
                pass

    def _try_reconnect(self, now):
        if now < self._next_reconnect:
            return
        self._next_reconnect = now + self.RECONNECT_PERIOD
        try:
            self.connect(self.interface)
        except CanInterfaceDown:
            self.diagnosis = (f"{self.interface} 인터페이스 DOWN (USB 재연결 후 꺼진 상태) · "
                              f"'연결 끊기' → '연결' 로 다시 활성화")
            return
        except (OSError, ImportError):
            self.diagnosis = f"CAN 어댑터({self.interface}) 없음 · USB 케이블·허브 전원 확인 (자동 재연결 대기)"
            return
        self.events.append(("done", f"[{self.interface}] CAN 자동 재연결 완료\n"))

    # ---------- 원인 진단 ----------
    def _diagnose(self, now, fresh):
        name = self.interface
        net = Path("/sys/class/net", name)
        if not net.exists():
            return f"CAN 어댑터({name}) 없음 · USB 케이블·허브 전원 확인"
        try:
            if not int((net / "flags").read_text(), 16) & 1:
                return f"{name} 인터페이스 DOWN · '연결 끊기' → '연결' 로 다시 활성화"
            rx = int((net / "statistics" / "rx_packets").read_text())
        except (OSError, ValueError):
            return None
        state, bus_error = None, 0
        try:
            out = subprocess.run(["ip", "-details", "-json", "link", "show", name],
                                 capture_output=True, text=True, timeout=.5).stdout
            info = json.loads(out)[0].get("linkinfo", {})
            state = info.get("info_data", {}).get("state")
            bus_error = int(info.get("info_xstats", {}).get("bus_error", 0))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
        previous, self._rx_sample = self._rx_sample, (now, rx, bus_error)
        if state in ("BUS-OFF", "ERROR-PASSIVE", "ERROR-WARNING", "STOPPED"):
            return f"CAN 버스 오류 ({state}) · bitrate 1M·CAN_H/L 배선·종단저항 확인, PiPER 전원 확인"
        if previous is None:
            return None  # 다음 샘플과 비교해서 판단
        if bus_error > previous[2]:
            return "CAN 버스 오류 증가 중 · bitrate 1M·CAN_H/L 배선·종단저항 확인"
        if rx == previous[1]:
            return "어댑터 정상 · PiPER 에서 수신 0 → 팔 전원·비상정지·CAN 케이블 확인"
        missing = ", ".join(f"{ident:#x}" for ident in FEEDBACK_IDS if ident not in fresh)
        return f"CAN 프레임은 수신 중이나 PiPER 피드백 누락 ({missing}) · 팔 상태·CAN 배선 확인"

    def _update_mode(self, now):
        if self.mode_ready:
            self._mode_deadline = None
            self.mode_error = None
            return
        if not self.mode_pending:
            return
        if now >= self._mode_deadline:
            self.mode_error = ("CAN/MOVE_J 응답이 없습니다." if self._mode_sent
                               else "모드 전환에 필요한 PiPER 상태 피드백이 없습니다 "
                                    "(피드백이 돌아오면 자동 재시도).")
        elif not self._mode_sent and now - self.received.get(ARM_STATUS_ID, float("-inf")) < .75:
            status = self.status
            if status[0] not in (0, 1) or status[1] != 0 or status[6:8] != b"\x00\x00":
                self.mode_error = f"현재 PiPER 상태에서 모드를 전환할 수 없습니다 ({status.hex()})."
            else:
                self._request_move_j()
        if self.mode_error is not None:
            self._mode_deadline = None

    def _request_move_j(self):
        import fcntl

        import can

        try:
            with MOTION_LOCK.open("a") as lockfile:
                fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.bus.send(can.Message(arbitration_id=0x151, data=move_j_mode_payload(5),
                                          is_extended_id=False), timeout=.03)
        except (OSError, can.CanError) as error:
            self.mode_error = f"CAN/MOVE_J 명령 전송 실패: {error}"
        else:
            self._mode_sent = True
            self._mode_deadline = monotonic() + 2

    def disconnect(self):
        """사용자 '연결 끊기' — 자동 재연결도 멈춘다."""
        self.want_connected = False
        self.diagnosis = None
        self._rx_sample = None
        bus, self.bus = self.bus, None
        self.received.clear()
        self.status = None
        self.mode_error = None
        self._mode_deadline = None
        if bus is not None:
            bus.shutdown()
