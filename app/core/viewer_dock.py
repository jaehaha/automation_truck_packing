"""MuJoCo 뷰어 창을 화면 오른쪽 반으로 옮기기 (Mac: osascript, Linux: wmctrl). 한 번 시도하고 결과를 돌려준다."""
from __future__ import annotations

import shutil
import subprocess
import sys

from app.paths import IS_MAC


def try_place_viewer(x: int, y: int, w: int, h: int) -> str | None:
    """성공하면 설명 문자열, 아직 못 찾았으면 None."""
    if IS_MAC:
        apple = (
            'set moved to "none"\n'
            'tell application "System Events"\n'
            '  repeat with p in (every process)\n'
            '    try\n'
            '      repeat with w in (every window of p)\n'
            '        try\n'
            '          if name of w contains "MuJoCo" then\n'
            f'            set position of w to {{{x}, {y}}}\n'
            f'            set size of w to {{{w}, {h}}}\n'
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
            r = subprocess.run(["osascript", "-e", apple], capture_output=True, text=True, timeout=2)
            out = r.stdout.strip()
            if out and out != "none":
                return f"{out} 의 MuJoCo 창을 오른쪽으로 이동"
        except Exception:
            pass
    elif sys.platform.startswith("linux") and shutil.which("wmctrl"):
        try:
            r = subprocess.run(["wmctrl", "-l"], capture_output=True, text=True, timeout=2)
            if "MuJoCo" in r.stdout:
                subprocess.run(["wmctrl", "-r", "MuJoCo", "-e", f"0,{x},{y},{w},{h}"], timeout=2)
                return "MuJoCo 창을 오른쪽으로 이동"
        except Exception:
            pass
    return None
