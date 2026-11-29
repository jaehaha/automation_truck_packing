"""Passive PiPER feedback over Linux SocketCAN."""

from pathlib import Path
import socket
import sys
from time import monotonic, time


FEEDBACK_IDS = (0x2A1, 0x2A5, 0x2A6, 0x2A7)


class CanInterfaceDown(OSError):
    pass


class PiperCanLink:
    def __init__(self):
        self.bus = None
        self.received = {}

    def connect(self, interface):
        if not sys.platform.startswith("linux"):
            raise OSError("PiPER CAN 연결은 Linux SocketCAN에서 지원합니다.")
        socket.if_nametoindex(interface)
        flags = Path("/sys/class/net", interface, "flags").read_text()
        if not int(flags, 16) & 1:  # Linux IFF_UP
            raise CanInterfaceDown(f"{interface} 인터페이스가 내려가 있습니다.")

        import can

        filters = [{"can_id": ident, "can_mask": 0x7FF, "extended": False} for ident in FEEDBACK_IDS]
        try:
            self.bus = can.Bus(interface="socketcan", channel=interface, can_filters=filters)
        except can.CanError as error:
            raise OSError(str(error)) from error
        self.received.clear()

    def poll(self):
        """Read queued feedback without blocking Tk and return the fresh IDs."""
        import can

        now, wall_now = monotonic(), time()
        for _ in range(512):
            try:
                message = self.bus.recv(timeout=0)
            except can.CanError as error:
                raise OSError(str(error)) from error
            if message is None:
                break
            if (message.arbitration_id in FEEDBACK_IDS and len(message.data) == 8
                    and not message.is_error_frame and not message.is_extended_id and not message.is_remote_frame):
                age = max(0, wall_now - message.timestamp) if message.timestamp > 0 else 0
                self.received[message.arbitration_id] = now - age
        return {ident for ident, received_at in self.received.items() if now - received_at < .75}

    def disconnect(self):
        bus, self.bus = self.bus, None
        self.received.clear()
        if bus is not None:
            bus.shutdown()
