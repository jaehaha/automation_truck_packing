"""영상 장치 찾기 — /dev/videoN 번호 대신 '어떤 카메라인지'로 고른다.

USB 허브가 리셋되거나 케이블을 다시 꽂으면 커널이 /dev/videoN 번호를 새로 매긴다.
그래서 GUI·설정에는 번호 대신 키 "<USB 제품명>|<시리얼>|if<인터페이스>|<노드 index>" 를 저장하고,
쓸 때마다 resolve() 로 현재 번호를 찾는다. 같은 제품이 두 대면 시리얼로 구분된다 (시리얼이 없으면 먼저 찾은 것).

  python modules/camera/using/devices.py      # 지금 보이는 카메라 목록
"""
from __future__ import annotations

import fcntl
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

_SYS = Path("/sys/class/video4linux")
CONFIG_PATH = Path(__file__).resolve().parents[1] / "camera_config.json"
_VIDIOC_QUERYCAP = 0x80685600          # _IOR('V', 0, struct v4l2_capability[104])
_CAP_VIDEO_CAPTURE = 0x00000001
_CAP_DEVICE_CAPS = 0x80000000


@dataclass
class VideoDevice:
    index: int          # /dev/video<index>
    key: str            # 번호가 바뀌어도 같은 값
    label: str          # 사람이 읽는 이름

    @property
    def node(self) -> str:
        return f"/dev/video{self.index}"


def _read(p: Path) -> str:
    try:
        return p.read_text().strip()
    except OSError:
        return ""


def _is_capture(node: str) -> bool:
    """영상 캡처 노드인지 (메타데이터 노드 제외). 다른 프로그램이 쓰는 중이어도 확인 가능."""
    try:
        fd = os.open(node, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf)
        caps, device_caps = struct.unpack_from("<II", buf, 84)
        return bool((device_caps if caps & _CAP_DEVICE_CAPS else caps) & _CAP_VIDEO_CAPTURE)
    except OSError:
        return False
    finally:
        os.close(fd)


def list_cameras() -> list[VideoDevice]:
    if not sys.platform.startswith("linux") or not _SYS.exists():
        return []
    out = []
    for d in sorted(_SYS.glob("video*"), key=lambda p: int(p.name[5:])):
        n = int(d.name[5:])
        if not _is_capture(f"/dev/video{n}"):
            continue
        intf = (d / "device").resolve()                  # .../1-7.7:1.3 (USB 인터페이스)
        usb = intf.parent                                 # .../1-7.7     (USB 장치)
        product = _read(usb / "product") or _read(d / "name") or "video"
        serial = _read(usb / "serial")
        ifnum = _read(intf / "bInterfaceNumber") or "?"
        node_idx = _read(d / "index") or "0"
        key = f"{product}|{serial}|if{ifnum}|{node_idx}"
        kind = ""
        if "RealSense" in product:
            kind = {"03": " RGB", "00": " depth" if node_idx == "0" else " IR"}.get(ifnum, f" if{ifnum}")
        short = "D435" if "RealSense" in product and "435" in product else product
        out.append(VideoDevice(n, key, f"{short}{kind}"))
    # 같은 이름이 여럿이면 번호를 붙인다 (예: 같은 웹캠 두 대)
    for dev in out:
        if sum(o.label == dev.label for o in out) > 1:
            dev.label += f" #{dev.key.split('|')[1] or dev.index}"
    return out


def resolve(key: str, cams: list[VideoDevice] | None = None) -> VideoDevice | None:
    """키 → 지금의 장치. 숫자만 넣으면 /dev/video<숫자> (예전 방식 호환)."""
    key = (key or "").strip()
    if not key:
        return None
    cams = list_cameras() if cams is None else cams
    if key.isdigit():
        n = int(key)
        return next((c for c in cams if c.index == n), None)
    exact = next((c for c in cams if c.key == key), None)
    if exact is not None:
        return exact
    # 시리얼만 다른 경우: 같은 카메라라도 USB 2 ↔ USB 3 포트에 따라 시리얼이 비어 보일 수 있다 (D435).
    product, serial, *rest = key.split("|")
    for c in cams:
        c_product, c_serial, *c_rest = c.key.split("|")
        if (c_product, c_rest) == (product, rest) and (not serial or not c_serial):
            return c
    return None


def default_key(role: str, cams: list[VideoDevice] | None = None) -> str:
    """설정이 없을 때의 기본값: overview = D435 RGB, wrist = RealSense 가 아닌 첫 카메라."""
    cams = list_cameras() if cams is None else cams
    if role == "overview":
        pick = next((c for c in cams if c.label.startswith("D435 RGB")), None)
    else:
        pick = next((c for c in cams if "RealSense" not in c.key), None)
    return pick.key if pick else ""


def saved_key(role: str) -> str | None:
    """camera_config.json 의 roles.<role>.device (없으면 None)."""
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["roles"][role].get("device")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_key(role: str, key: str) -> None:
    """GUI 에서 고른 장치를 roles.<role>.device 에 저장 (다른 설정은 유지)."""
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    cfg.setdefault("roles", {}).setdefault(role, {})["device"] = key
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def capture_size(role: str) -> tuple[int, int] | None:
    """camera_config.json 의 roles.<role>.capture_size (없으면 None = 장치 기본 해상도)."""
    try:
        size = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["roles"][role].get("capture_size")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (int(size[0]), int(size[1])) if size else None


def open_capture(cv2, dev: VideoDevice, size: tuple[int, int] | None = None):
    """V4L2 로 열고 (가능하면) 해상도를 맞춘 cv2.VideoCapture. 못 열면 None."""
    cap = cv2.VideoCapture(dev.index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    if size:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # 오래된 프레임이 쌓이지 않게
    return cap


if __name__ == "__main__":
    for c in list_cameras():
        print(f"{c.node:12} {c.label:20} key={c.key}")
