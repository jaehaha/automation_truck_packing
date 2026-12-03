"""실물 작업 → GUI 요청 (레일·흡착). GUI 가 시리얼을 잡고 있으므로 stdout 으로 요청하고 stdin 으로 OK / FAIL 을 받는다."""
from __future__ import annotations

import sys

PLAY_PREFIX = "[PLAY] "   # GUI 가 이 접두사로 레일·흡착 요청을 알아본다 (app/core/simjob.py PLAY_PREFIX 와 같게)


def request(command):
    """GUI 에 레일·흡착 동작을 요청하고 답을 기다린다."""
    print(PLAY_PREFIX + command, flush=True)
    reply = sys.stdin.readline().strip()
    if reply != "OK":
        raise RuntimeError(f"{command} 실패: {reply[5:] if reply.startswith('FAIL ') else reply or 'GUI 응답 없음'}")
