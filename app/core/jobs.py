"""subprocess 실행 + stdout 스트리밍. 로그는 (tag, text) 튜플로 queue 에 쌓인다.

tag: cmd · out · warn · err · done · note
"""
from __future__ import annotations

import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from app.paths import FROZEN, IS_MAC, ROOT


def python_argv(need_viewer: bool) -> list[str]:
    """스크립트를 돌릴 파이썬 명령 앞부분.

    - 개발 환경: 현재 인터프리터 (Mac + 뷰어 필요 → mjpython)
    - 빌드된 앱: 자기 자신을 `--run` 모드로 다시 띄워 번들된 인터프리터로 스크립트를 실행 (app/main.py 참고)
    """
    if FROZEN:
        return [sys.executable, "--run"]
    if IS_MAC and need_viewer and shutil.which("mjpython"):
        return ["mjpython"]
    return [sys.executable]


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
