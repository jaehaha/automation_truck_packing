"""좌표 (X, Y, Z) [mm] 로 이동 — 5제약 IK 로 팔 관절과 레일 위치를 함께 정한다 (modules/arm/ik/xyz/planner.py).
gui.py 는 건드리지 않는다. 터미널에서 직접 부른다.

  python manager/goto_xyz.py 1095 130 120                                    # 계획 + 보낼 명령 출력만 (안 움직임)
  python manager/goto_xyz.py 1095 130 120 --sim                              # MuJoCo 뷰어에서 시뮬 (모델값)
  python manager/goto_xyz.py 1095 130 120 --real --port /dev/ttyACM0         # 실물: 레일(아두이노) + 팔(PiPER CAN)
  python manager/goto_xyz.py 1095 130 120 --measured 1101 127 118             # 좌표계 보정: 거기로 간 뒤 실측한 좌표 → calib.json 베이스 위치 수정
      --can can0  --speed 30 (deg/s)  --no-rail (레일은 직접 놓고 팔만)  --no-check (시뮬 충돌 검사 생략)

실물 순서: 보낼 명령 출력 → 시뮬 충돌 검사 → 팔이 mv_pos 근처인지 확인 → 아두이노 MOVE s (DONE 대기) → 팔 pre-place → 삽입 8 행을 한 경로로 (_move_real 에 [n, 6] 경로를 주면 중간 정지 없이 통과).
해가 없거나 검사에 걸리면 아무 신호도 보내지 않는다. 돌아오기는 기존 mv_pos (GUI arm 화면 또는 test_play).
레일은 미리 INITIALIZE 돼 있어야 한다 (GUI Rail 화면 Initialize, 0 = 투입 쪽 끝). 보정값: modules/arm/ik/xyz/calib.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "manager"), str(ROOT / "modules" / "arm"), str(ROOT / "modules" / "arm" / "ik" / "xyz")]
import planner                                   # noqa: E402
import skills                                    # noqa: E402

PREFIX = "[xyz] "
TRAVEL_TOL_DEG = 10.0          # 실물: 레일을 움직이기 전 팔이 mv_pos 에서 이만큼 안에 있어야 한다
RAIL_TIMEOUT_S = 90.0


def _say(text):
    print(PREFIX + text, flush=True)


def _plan(X, Y, Z, calib):
    _say(f"목표 X {X:.0f} Y {Y:.0f} Z {Z:.0f} mm (베이스 x0 {calib['base_x0_mm']:.0f}, tcp {calib['tcp_mm']:.1f})")
    log = []
    p = planner.plan(X, Y, Z, calib, log)
    for line in log:
        _say(line.strip())
    if p is None:
        _say("해 없음 — 움직이지 않습니다 (레일 창 밖이거나 삽입 경로가 안 풀림)")
    return p


def _to_sim(X, s_mm, calib):
    """실물 (X, s) → 시뮬 모델 좌표 (X_sim, s_sim) [mm]. 모델 베이스는 레일 0 에서 x 210, tcp 147.5 라
    점은 베이스 x0 차이만큼, 레일은 tcp 길이 차이만큼 옮겨야 모델 tcp 가 옮긴 점에 닿는다 (관절행은 같다)."""
    M = planner.SIM_CALIB
    return X + M["base_x0_mm"] - calib["base_x0_mm"], s_mm + calib["tcp_mm"] - M["tcp_mm"]


def _waypoints(cur7, s_mm, rows_deg):
    s = s_mm / 1000.0
    return [np.asarray(cur7, float), *[np.r_[s, np.radians(r)] for r in rows_deg]]


def _check(free, wps, what):
    bad = planner.check_path(free, wps)
    if bad is None:
        _say(f"시뮬 충돌 검사 통과 ({what})")
        return True
    _say(f"시뮬 충돌 검사 실패: {what} {bad + 1}/{len(wps) - 1} 구간 — 움직이지 않습니다")
    return False


def commands(s_mm, rows, port, can):
    """실물에 보낼 명령 목록 (출력용)."""
    out = [f"아두이노({port}): MOVE {s_mm:.3f}  → DONE 대기"] if port else ["레일: 직접 놓는다 (--no-rail)"]
    out += [f"PiPER({can}) _move_real pre-place: {np.round(rows[0], 1).tolist()} deg",
            f"PiPER({can}) _move_real 삽입 (경로 {len(rows) - 1} 행, 한 번에): " + " → ".join(str(np.round(r, 1).tolist()) for r in rows[1:])]
    return out


# ------------------------------------------------------------ 시뮬
def run_sim(robot, X, Y, Z, speed: float = 0.3, free=None) -> bool:
    """Robot.sim 으로 (좌표는 모델 월드). speed 는 Robot.follow 배율. → 도착했는가."""
    p = _plan(X, Y, Z, planner.SIM_CALIB)
    if p is None:
        return False
    return exec_sim(robot, p, speed, free)


def exec_sim(robot, plan, speed: float = 0.3, free=None) -> bool:
    """미리 푼 plan = (s_mm, rows_deg) (planner.plan, SIM_CALIB) 을 Robot.sim 으로 실행. demo.py 가 쓴다."""
    s_mm, rows = plan
    state = robot.state()
    wps = _waypoints(np.r_[state.rail, state.q], s_mm, rows)
    if free is not None:
        ok = _check(free, wps, "이동 + 삽입")
        robot.rail.command(state.rail); robot.arm.command(state.q)        # free() 가 qpos 를 마지막 검사 자세에 둔다 → 되돌린다
        if not ok:
            return False
    _say(f"레일 {s_mm:.0f} mm + pre-place 로 이동 (관절 보간)")
    robot.follow(wps[:2], speed=speed)
    _say(f"삽입 {len(rows) - 1} 단계")
    robot.follow(wps[1:], speed=speed)
    _say("도착")
    return True


def sim_viewer(X, Y, Z, speed):
    import mujoco
    import mujoco.viewer
    from robot import Robot
    from stacking import READY, Stacker, set_view

    st = Stacker([1]); st.d.qpos[:] = READY; mujoco.mj_forward(st.m, st.d)
    with mujoco.viewer.launch_passive(st.m, st.d) as v:
        set_view(v.cam)
        robot = Robot.sim(st.m, st.d, on_step=v.sync)
        ok = run_sim(robot, X, Y, Z, speed, free=st.free)
        _say("뷰어를 닫으면 끝납니다")
        while v.is_running():
            v.sync(); time.sleep(0.05)
    return ok


# ------------------------------------------------------------ 실물
def run_real(X, Y, Z, port, can="can0", speed_deg_s=30.0, check=True, dry=False) -> bool:
    """실물. 레일은 아두이노 (port=None 이면 안 움직임), 팔은 PiPER CAN. dry=True 면 명령만 출력."""
    calib = planner.load_calib()
    p = _plan(X, Y, Z, calib)
    if p is None:
        return False
    s_mm, rows = p
    _say("보낼 명령:")
    for c in commands(s_mm, rows, port, can):
        print("    " + c, flush=True)
    if dry:
        _say("--real 없음: 여기까지 (보내지 않음)")
        return True
    from arm import real_arm_session
    from arduino import Arduino

    ard = Arduino(port) if port else None
    with real_arm_session(can, speed_deg_s) as arm:
        q_now = arm.ready()
        far = float(np.max(np.abs(np.asarray(q_now, float) - skills.MV_POS_DEG)))
        if port and far > TRAVEL_TOL_DEG:
            _say(f"팔이 이동 자세(mv_pos) 가 아닙니다 (최대 {far:.1f}° 차이 > {TRAVEL_TOL_DEG:g}°) — 삽입된 채 레일을 끌 수 없습니다. 먼저 mv_pos. 움직이지 않습니다")
            return False
        if check:
            from stacking import Stacker
            _, s_sim = _to_sim(X, s_mm, calib)
            if not 0 <= s_sim <= 1000:
                _say(f"시뮬 검사 불가: 모델 레일 범위 밖 (모델 좌표 {s_sim:.0f} mm) — 움직이지 않습니다 (--no-check 로 생략 가능)")
                return False
            st = Stacker([1])
            # 레일이 먼저 s 에 도착한 뒤 팔이 움직이므로, 레일을 s_sim 에 둔 채 지금 관절에서 출발하는 팔 경로를 본다
            if not _check(st.free, _waypoints(np.r_[s_sim / 1000.0, np.radians(q_now)], s_sim, rows), "레일 도착 후 팔 이동 + 삽입"):
                return False
        if ard is not None:
            _say(f"아두이노 MOVE {s_mm:.3f} → DONE 대기")
            lines = ard.send_await(f"MOVE {s_mm:.3f}", "DONE", timeout=RAIL_TIMEOUT_S)
            _say("레일 도착: " + " | ".join(lines[-2:]))
        _say(f"팔 pre-place: {np.round(rows[0], 1).tolist()}")
        skills._move_real(arm, rows[0], None, speed_deg_s, name="pre-place")
        _say(f"삽입 {len(rows) - 1} 행을 한 경로로 (중간 정지 없음)")
        skills._move_real(arm, rows[1:], None, speed_deg_s, name="삽입")
        _say(f"도착: 실측 관절 {np.round(arm.read(), 1).tolist()} deg")
        _say(f"좌표계 보정하려면 접촉점 실측 뒤: goto_xyz.py {X:g} {Y:g} {Z:g} --measured X' Y' Z'")
    if ard is not None:
        ard.close()
    return True


def run_real_gui(channel, X, Y, Z, on_feedback=None, speed_deg_s=30.0, on_rail=None, free=None) -> bool:
    """GUI 개발자 모드 XYZ 탭 (실물 연동) 용. 팔을 enable 한 뒤 run_real_arm 을 한 번 부른다."""
    from arm import real_arm_session

    with real_arm_session(channel, speed_deg_s) as arm:
        return run_real_arm(arm, X, Y, Z, on_feedback, speed_deg_s, on_rail, free)


def run_real_arm(arm, X, Y, Z, on_feedback=None, speed_deg_s=30.0, on_rail=None, free=None) -> bool:
    """이미 enable 된 PiPER (real_arm_session 안) 로 (X, Y, Z) 이동. 여러 점을 이어서 갈 때 (demo.py) 쓴다.
    레일은 GUI 가 시리얼을 잡고 있으므로 test_play 와 같은 [PLAY] RAIL_START / RAIL_WAIT 요청(stdin 응답)으로 보낸다.
    free 는 stacking.Stacker.free (시뮬 충돌 검사, None 이면 생략). 해 없음·자세 불량·검사 실패면 아무 신호도 보내지 않는다."""
    calib = planner.load_calib()
    p = _plan(X, Y, Z, calib)
    if p is None:
        return False
    return exec_real_arm(arm, X, p, on_feedback, speed_deg_s, on_rail, free, calib)


def exec_real_arm(arm, X, plan, on_feedback=None, speed_deg_s=30.0, on_rail=None, free=None, calib=None) -> bool:
    """미리 푼 plan = (s_mm, rows_deg) (planner.plan, load_calib()) 을 enable 된 PiPER 로 실행 (run_real_arm 과 같은 순서).
    X 는 시뮬 검사·미리보기 좌표 환산에만 쓴다. demo.py 가 쓴다."""
    import test_play

    calib = planner.load_calib() if calib is None else calib
    s_mm, rows = plan
    _say("보낼 명령:")
    for c in commands(s_mm, rows, "GUI 아두이노 연결", "PiPER"):
        print("    " + c, flush=True)
    q_now = arm.ready()
    far = float(np.max(np.abs(np.asarray(q_now, float) - skills.MV_POS_DEG)))
    if far > TRAVEL_TOL_DEG:
        _say(f"팔이 이동 자세(mv_pos) 가 아닙니다 (최대 {far:.1f}° 차이 > {TRAVEL_TOL_DEG:g}°) — 삽입된 채 레일을 끌 수 없습니다. 먼저 mv_pos. 움직이지 않습니다")
        return False
    _, s_sim = _to_sim(X, s_mm, calib)          # 시뮬 미리보기는 모델 좌표 (레일 +12.5 mm)
    if free is not None:
        if not 0 <= s_sim <= 1000:
            _say(f"시뮬 검사 불가: 모델 레일 범위 밖 (모델 좌표 {s_sim:.0f} mm) — 움직이지 않습니다")
            return False
        ok = _check(free, _waypoints(np.r_[s_sim / 1000.0, np.radians(q_now)], s_sim, rows), "레일 도착 후 팔 이동 + 삽입")
        if on_feedback is not None:
            on_feedback(q_now)                   # free() 가 qpos 를 마지막 검사 자세에 둔다 → 미리보기를 실제 자세로
        if not ok:
            return False
    _say(f"레일 MOVE {s_mm:.3f} → DONE 대기")
    test_play._request(f"RAIL_START {s_mm:.3f}")
    test_play._request("RAIL_WAIT")
    if on_rail is not None:
        on_rail(s_sim)
    _say(f"팔 pre-place: {np.round(rows[0], 1).tolist()}")
    skills._move_real(arm, rows[0], on_feedback, speed_deg_s, name="pre-place")
    _say(f"삽입 {len(rows) - 1} 행을 한 경로로 (중간 정지 없음)")
    skills._move_real(arm, rows[1:], on_feedback, speed_deg_s, name="삽입")
    _say(f"도착: 실측 관절 {np.round(arm.read(), 1).tolist()} deg")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xyz", type=float, nargs=3, metavar=("X", "Y", "Z"), help="접촉면 월드 좌표 [mm]")
    ap.add_argument("--sim", action="store_true", help="MuJoCo 뷰어에서 시뮬 (모델값)")
    ap.add_argument("--real", action="store_true", help="실물로 신호를 보낸다")
    ap.add_argument("--port", default="/dev/ttyACM0", help="아두이노 시리얼 포트 (레일)")
    ap.add_argument("--can", default="can0", help="PiPER CAN 인터페이스")
    ap.add_argument("--speed", type=float, default=30.0, help="팔 관절 속도 deg/s (실물) / follow 배율 ×30 (시뮬)")
    ap.add_argument("--no-rail", action="store_true", help="레일은 보내지 않는다 (직접 놓은 상태에서 팔만)")
    ap.add_argument("--no-check", action="store_true", help="시뮬 충돌 검사 생략")
    ap.add_argument("--measured", type=float, nargs=3, metavar=("X'", "Y'", "Z'"),
                    help="좌표계 보정: X Y Z 로 간 뒤 실측한 컨테이너 좌표 [mm]. 움직이지 않고 calib.json 베이스 위치만 고친다")
    a = ap.parse_args()
    X, Y, Z = a.xyz
    if a.measured:
        r = planner.calibrate(a.xyz, a.measured)
        _say(f"보정 Δ(실측 − 명령) = {np.round(r['delta_mm'], 2).tolist()} mm → {r['old']} → {r['new']} ({planner.CALIB_PATH})")
        sys.exit(0)
    if a.sim:
        ok = sim_viewer(X, Y, Z, a.speed / 30.0)
    else:
        ok = run_real(X, Y, Z, None if a.no_rail else a.port, a.can, a.speed, check=not a.no_check, dry=not a.real)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
