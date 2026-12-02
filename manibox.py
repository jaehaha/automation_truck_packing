"""ManiBox 데스크톱 앱 실행 (PySide6). `python manibox.py` — gui.py(tkinter) 와 같은 기능, 새 UI."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
