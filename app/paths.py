"""프로젝트 경로·상수. GUI 프레임워크와 무관."""
from __future__ import annotations

import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))   # PyInstaller 로 빌드된 실행 파일인지

if FROZEN:
    # 빌드 시 프로젝트 전체(manager/, modules/, demo.py …)를 _internal/project 로 묶는다 (ManiBox.spec 참고).
    ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "project"
else:
    ROOT = Path(__file__).resolve().parent.parent

IS_MAC = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

ARM_MAX_SPEED_DEG_S = 150.0  # modules/arm/skills.py REAL_MAX_SPEED_DEG_S 와 같게 유지
SEQUENCE_DIR = ROOT / "manager" / "sequence"
DEFAULT_INPUT = SEQUENCE_DIR / "input.json"
DEFAULT_MOVES = SEQUENCE_DIR / "moves.json"
PACKING_DIR = ROOT / "modules" / "packing_algorithm"
ICON_PATH = ROOT / "assets" / "icon.png"
KB_TARGET_MARKER = ROOT / "modules" / "camera" / "target_marker.json"   # skills.TARGET_MARKER 와 같은 파일
KB_STORAGE = ROOT / "modules" / "arm" / "storage.json"                   # [[j1..j6 deg], ...]

DEFAULT_PORT = "/dev/tty.usbmodem0001" if IS_MAC else "/dev/ttyACM0"
