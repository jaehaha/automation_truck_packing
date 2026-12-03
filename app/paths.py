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
# 적재 공간 기준 (입구 끝 X 0 · 옆벽 Y 0 · 바닥판 윗면 Z 0, 자로 잰 mm) → 모델 월드 mm 로 더할 값. XYZ 탭이 쓴다.
XYZ_ORIGIN_WORLD_MM = (41.0, 40.0, 52.0)   # moves.json container_origin: 입구 x 41, 옆벽 y 40, 바닥 z 52
CONTAINER_MM = (1220.0, 480.0)              # 실측 적재 공간 깊이 X · 폭 Y
RAIL_STATE = ROOT / "logs" / "rail_position.json"                        # 마지막 레일 위치 — 아두이노 재연결 때 MEASURE 로 복원

DEFAULT_PORT = "/dev/tty.usbmodem0001" if IS_MAC else "/dev/ttyACM0"
