"""ManiBox 앱 엔트리.

    python -m app.main              # 개발 환경
    ManiBox[.app|.exe]              # PyInstaller 빌드 (ManiBox.spec)
    ManiBox --run script.py [args]  # 빌드된 앱이 자기 번들 인터프리터로 스크립트를 실행 (GUI 가 subprocess 로 쓴다)
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def _run_script(argv: list[str]) -> int:
    """`--run script.py args...` — 번들된 파이썬으로 프로젝트 스크립트를 __main__ 으로 실행."""
    if not argv:
        print("usage: --run <script.py> [args...]", file=sys.stderr)
        return 2
    script = Path(argv[0]).resolve()
    sys.argv = [str(script), *argv[1:]]
    sys.path.insert(0, str(script.parent))
    sys.path.insert(0, os.getcwd())
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        return int(e.code or 0) if not isinstance(e.code, str) else 1
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--run":
        return _run_script(sys.argv[2:])

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from app.paths import IS_MAC, ROOT
    from app.ui.main_window import MainWindow
    from app.ui.theme import QSS, UI_FONT

    os.chdir(ROOT)   # subprocess 들의 cwd 기본값 · 상대 경로 기준
    print(f"[gui] 시작  python={sys.executable}  platform={sys.platform}  root={ROOT}", flush=True)

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("ManiBox")
    app.setStyle("Fusion")
    if not IS_MAC:
        app.setFont(QFont(UI_FONT, 10))
    app.setStyleSheet(QSS)

    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    print("[gui] 창 표시됨.", flush=True)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
