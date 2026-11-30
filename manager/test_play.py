"""test play — record.md 의 한 사이클을 처음부터 끝까지 시험 재생 (개발자 모드 'test play' 버튼).

  1 reset                레일 0 + 관절 mv_pos (동시)
  2 approach_to_buffer
  3 grip                 흡착 ON
  4 mv_pos
  5 rail(700)
  6 packing
  7 un_grip              흡착 OFF
  8 rail(home) + mv_pos  (동시 — 1 단계 reset 과 같은 동작)

run_sim  — Robot.sim 하나로 전부 시뮬.
run_real — 팔은 이 프로세스가 PiPER CAN 으로 직접 구동. 레일·흡착은 GUI 가 가진 아두이노 연결로
           구동하도록 stdout 에 `[PLAY] <요청>` 을 찍고, GUI 가 stdin 으로 `OK` / `FAIL <이유>` 를 답한다.
             RAIL_START <mm>  MOVE 전송 (기다리지 않음)    RAIL_WAIT  레일 DONE 까지 대기
             SUCTION ON|OFF   흡착 전송 후 응답까지 대기
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "modules" / "arm"))

import skills                                      # noqa: E402

RAIL_PLACE_MM = 670.0     # 5 단계 레일 목표
RAIL_HOME_MM = 0.0
GRIP_SETTLE_S = 1.0       # 흡착 ON 뒤 진공이 잡힐 때까지 기다린 다음 팔을 움직인다
PLAY_PREFIX = "[PLAY] "   # GUI 가 이 접두사로 레일·흡착 요청을 알아본다


def _step(number, text):
    print(f"[test play] {number}/8 {text}", flush=True)


# ---------- 시뮬 ----------
def run_sim(robot, speed: float = 0.3):
    """speed 는 Robot.follow 배율 (GUI 가 팔 속도 deg/s 에서 환산)."""
    def rail(mm):
        state = robot.state()
        cur = np.r_[state.rail, state.q]
        tgt = cur.copy()
        tgt[0] = mm / 1000.0                       # Rail API 는 m, 아두이노는 mm (0 점 동일)
        robot.follow([cur, tgt], speed=speed)

    _step(1, "reset (레일 0 + mv_pos)"); skills.reset(robot, speed)
    _step(2, "approach_to_buffer");      skills.approach_to_buffer(robot, speed)         # 실물과 같은 고정 자세
    _step(3, "grip");                    robot.suction.grip()
    _step(4, "mv_pos");                  skills.mv_pos(robot, speed)
    _step(5, f"rail({RAIL_PLACE_MM:g})"); rail(RAIL_PLACE_MM)
    _step(6, "packing");                 skills.packing(robot, speed)
    _step(7, "un_grip");                 robot.suction.un_grip()
    _step(8, "rail(home) + mv_pos (동시)"); skills.reset(robot, speed)


# ---------- 실물 ----------
def _request(command):
    """GUI 에 레일·흡착 동작을 요청하고 답을 기다린다."""
    print(PLAY_PREFIX + command, flush=True)
    reply = sys.stdin.readline().strip()
    if reply != "OK":
        raise RuntimeError(f"{command} 실패: {reply[5:] if reply.startswith('FAIL ') else reply or 'GUI 응답 없음'}")


def run_real(channel, on_feedback=None, speed_deg_s: float = 30.0, on_rail=None):
    """팔은 한 번 enable 한 채로 8 단계를 이어서 실행. on_rail(mm) 은 레일 도착 때마다 호출 (시뮬 화면 갱신용)."""
    from arm import real_arm_session

    def rail(mm):
        _request(f"RAIL_START {mm:.3f}")
        _request("RAIL_WAIT")
        if on_rail is not None:
            on_rail(mm)

    def suction(on):
        _request(f"SUCTION {'ON' if on else 'OFF'}")

    def rail_home_with_mv_pos():
        """레일 0 과 팔 mv_pos 를 동시에: 레일은 아두이노가 혼자 움직이고, 그동안 팔 이동 → 둘 다 끝나면 다음."""
        _request(f"RAIL_START {RAIL_HOME_MM:.3f}")
        skills.reset_real(arm, **kw)
        _request("RAIL_WAIT")
        if on_rail is not None:
            on_rail(RAIL_HOME_MM)

    kw = dict(on_feedback=on_feedback, speed_deg_s=speed_deg_s)
    with real_arm_session(channel, speed_deg_s) as arm:
        _step(1, "reset (레일 0 + mv_pos)");  rail_home_with_mv_pos()
        _step(2, "approach_to_buffer");       skills.approach_to_buffer_real(arm, **kw)
        _step(3, "grip");                     suction(True); time.sleep(GRIP_SETTLE_S)
        _step(4, "mv_pos");                   skills.mv_pos_real(arm, **kw)
        _step(5, f"rail({RAIL_PLACE_MM:g})"); rail(RAIL_PLACE_MM)
        _step(6, "packing");                  skills.packing_real(arm, **kw)
        _step(7, "un_grip");                  suction(False)
        _step(8, "rail(home) + mv_pos (동시)"); rail_home_with_mv_pos()
