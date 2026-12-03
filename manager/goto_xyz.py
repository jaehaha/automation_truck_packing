"""좌표 (X, Y, Z) [mm] 로 이동 — 5제약 IK 로 팔 관절과 레일 위치를 함께 정한다 (modules/arm/ik/xyz/planner.py).
gui.py 는 건드리지 않는다. 터미널에서 직접 부른다.

  python manager/goto_xyz.py 1095 130 120                                    # 계획 + 보낼 명령 출력만 (안 움직임)
  python manager/goto_xyz.py 1095 130 120 --sim                              # MuJoCo 뷰어에서 시뮬 (모델값)
  python manager/goto_xyz.py 1095 130 120 --real --port /dev/ttyACM0         # 실물: 레일(아두이노) + 팔(PiPER CAN)
  python manager/goto_xyz.py 1095 130 120 --measured 1101 127 118             # 좌표계 보정: 거기로 간 뒤 실측한 좌표 → calib.json 베이스 위치 수정
      --can can0  --speed 30 (deg/s)  --no-rail (레일은 직접 놓고 팔만)  --no-check (시뮬 충돌 검사 생략)

실물 순서: 보낼 명령 출력 → 시뮬 충돌 검사 → 아두이노 MOVE s (DONE 대기) → 팔 pre-place → 삽입 8 행을 한 경로로 (_move_real 에 [n, 6] 경로를 주면 중간 정지 없이 통과).
해가 없거나 검사에 걸리면 아무 신호도 보내지 않는다. 팔은 어느 자세에서든 출발한다 (mv_pos 일 필요 없음) —
검사는 "레일 도착 후 지금 자세 → pre-place → 삽입" 만 본다. 지금 자세 그대로 레일이 가는 구간은 레일 현재 위치를 몰라 검사하지 않는다.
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
RAIL_TIMEOUT_S = 90.0


def _say(text):
    print(PREFIX + text, flush=True)


def _plan(X, Y, Z, calib, down=False):
    """down=True 면 컵이 연직 아래를 보는 자세 (planner.plan_down, 보정용). 아니면 컵이 +X 를 보는 삽입 (planner.plan)."""
    _say(f"목표 X {X:.0f} Y {Y:.0f} Z {Z:.0f} mm{' · 컵 아래로' if down else ''} (베이스 x0 {calib['base_x0_mm']:.0f}, tcp {calib['tcp_mm']:.1f})")
    log = []
    p = (planner.plan_down if down else planner.plan)(X, Y, Z, calib, log)
    for line in log:
        _say(line.strip())
    if p is None:
        _say("해 없음 — 움직이지 않습니다 (레일 창 밖이거나 삽입 경로가 안 풀림)")
    return p


def _to_sim(X, s_mm, calib, down=False):
    """실물 (X, s) → 시뮬 모델 좌표 (X_sim, s_sim) [mm]. calib.json 은 컨테이너 실측 모서리로 보정돼 모델 월드와 같은
    좌표라 (벽·가벽이 같은 자리) 점은 그대로 두고, 레일만 옮겨 모델 베이스를 실물 베이스 자리에 둔다
    (모델 베이스는 레일 0 에서 x 210). 컵을 +X 로 볼 때는 tcp 길이 차이 (160 − 147.5) 만큼 더 옮겨 모델 컵 끝이 실물 컵 끝에 온다.
    컵이 아래를 보면 tcp 는 높이에만 들어 레일로 맞출 수 없다 (모델 컵이 12.5 mm 높다 — 바닥 검사가 그만큼 낙관적)."""
    M = planner.SIM_CALIB
    s_sim = s_mm + calib["base_x0_mm"] - M["base_x0_mm"]
    if not down:
        s_sim += calib["tcp_mm"] - M["tcp_mm"]
    return X, s_sim


def align_model(free, calib):
    """실물 검사 전: 모델 캐리지 (베이스) 의 y·z 를 calib 의 실측 베이스로 옮긴다. _to_sim 은 레일(x) 만 맞추므로
    이게 없으면 모델 팔이 실물보다 (280 − base_y, 672 − base_z) 만큼 어긋나 바닥 검사가 그만큼 틀린다. free = Stacker.free."""
    st = getattr(free, "__self__", None)
    if st is not None:
        st.m.body_pos[st.m.body("carriage").id, 1:] = (calib["base_y_mm"] / 1000.0, calib["base_z_mm"] / 1000.0)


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
def run_sim(robot, X, Y, Z, speed: float = 0.3, free=None, down=False, arm_first=False, plan=None) -> bool:
    """Robot.sim 으로 (좌표는 모델 월드). speed 는 Robot.follow 배율. → 도착했는가.
    plan = 미리 푼 (s_mm, rows_deg) (SIM_CALIB) 이면 IK 를 다시 풀지 않는다 (GUI pack 스킬 블럭)."""
    p = plan if plan is not None else _plan(X, Y, Z, planner.SIM_CALIB, down)
    if p is None:
        return False
    return exec_sim(robot, p, speed, free, arm_first)


def _arm_first_waypoints(cur7, s_mm, rows_deg):
    """팔 먼저: 지금 레일에서 pre-place → 삽입을 다 한 뒤 마지막 자세 그대로 레일만 s 로."""
    cur7 = np.asarray(cur7, float)
    return [cur7, *[np.r_[cur7[0], np.radians(r)] for r in rows_deg], np.r_[s_mm / 1000.0, np.radians(rows_deg[-1])]]


def exec_sim(robot, plan, speed: float = 0.3, free=None, arm_first=False) -> bool:
    """미리 푼 plan = (s_mm, rows_deg) (planner.plan, SIM_CALIB) 을 Robot.sim 으로 실행. demo.py 가 쓴다.
    arm_first=True 면 팔을 지금 레일에서 끝까지 움직인 뒤 레일을 옮긴다 (GUI XYZ 블럭)."""
    s_mm, rows = plan
    state = robot.state()
    if arm_first:
        wps = _arm_first_waypoints(np.r_[state.rail, state.q], s_mm, rows)
        if free is not None:
            ok = _check(free, wps, "팔 이동 + 삽입 → 레일 이동")
            robot.rail.command(state.rail); robot.arm.command(state.q)
            if not ok:
                return False
        _say(f"팔 먼저: pre-place + 삽입 {len(rows) - 1} 단계 (레일 그대로)")
        robot.follow(wps[:-1], speed=speed)
        _say(f"레일 {s_mm:.0f} mm 로 이동")
        robot.follow(wps[-2:], speed=speed)
        _say("도착")
        return True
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
        if check:
            from stacking import Stacker
            _, s_sim = _to_sim(X, s_mm, calib)
            if not 0 <= s_sim <= 1000:
                _say(f"시뮬 검사 불가: 모델 레일 범위 밖 (모델 좌표 {s_sim:.0f} mm) — 움직이지 않습니다 (--no-check 로 생략 가능)")
                return False
            st = Stacker([1])
            align_model(st.free, calib)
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


def run_real_gui(channel, X, Y, Z, on_feedback=None, speed_deg_s=30.0, on_rail=None, free=None, down=False, rail_now_mm=None,
                 plan=None, calib=None) -> bool:
    """GUI 개발자 모드 XYZ 탭 (실물 연동) 용. 팔을 enable 한 뒤 run_real_arm 을 한 번 부른다.
    rail_now_mm 을 주면 (XYZ 블럭) 팔을 지금 레일에서 끝까지 움직인 뒤 레일을 옮긴다.
    plan·calib = 미리 푼 (s_mm, rows_deg) 와 그때 쓴 보정값이면 IK 를 다시 풀지 않는다 (GUI pack 스킬 블럭)."""
    from arm import real_arm_session

    with real_arm_session(channel, speed_deg_s) as arm:
        return run_real_arm(arm, X, Y, Z, on_feedback, speed_deg_s, on_rail, free, down, rail_now_mm, plan, calib)


def run_real_arm(arm, X, Y, Z, on_feedback=None, speed_deg_s=30.0, on_rail=None, free=None, down=False, rail_now_mm=None,
                 plan=None, calib=None) -> bool:
    """이미 enable 된 PiPER (real_arm_session 안) 로 (X, Y, Z) 이동. 여러 점을 이어서 갈 때 (demo.py) 쓴다.
    레일은 GUI 가 시리얼을 잡고 있으므로 manager/play.py 의 [PLAY] RAIL_START / RAIL_WAIT 요청(stdin 응답)으로 보낸다.
    free 는 stacking.Stacker.free (시뮬 충돌 검사, None 이면 생략). 해 없음·자세 불량·검사 실패면 아무 신호도 보내지 않는다."""
    if plan is not None and calib is not None:
        _say(f"미리 푼 IK 사용: s = {plan[0]:.0f} mm, 삽입 {len(plan[1])} 행")
        p = plan
    else:
        calib = planner.load_calib()
        p = _plan(X, Y, Z, calib, down)
    if p is None:
        return False
    return exec_real_arm(arm, X, p, on_feedback, speed_deg_s, on_rail, free, calib, down, rail_now_mm)


def exec_real_arm(arm, X, plan, on_feedback=None, speed_deg_s=30.0, on_rail=None, free=None, calib=None, down=False,
                  rail_now_mm=None) -> bool:
    """미리 푼 plan = (s_mm, rows_deg) (planner.plan, load_calib()) 을 enable 된 PiPER 로 실행 (run_real_arm 과 같은 순서).
    X 는 시뮬 검사·미리보기 좌표 환산에만 쓴다. demo.py 가 쓴다."""
    import play

    calib = planner.load_calib() if calib is None else calib
    s_mm, rows = plan
    _say("보낼 명령:")
    for c in commands(s_mm, rows, "GUI 아두이노 연결", "PiPER"):
        print("    " + c, flush=True)
    q_now = arm.ready()
    _, s_sim = _to_sim(X, s_mm, calib, down)    # 시뮬 미리보기는 모델 좌표 (레일 +12.5 mm, 컵 아래로면 그대로)
    if rail_now_mm is not None:
        return _exec_real_arm_first(arm, s_mm, rows, s_sim, s_sim - s_mm + rail_now_mm, q_now, on_feedback, speed_deg_s, on_rail, free, calib)
    if free is not None:
        align_model(free, calib)
        if not 0 <= s_sim <= 1000:
            _say(f"시뮬 검사 불가: 모델 레일 범위 밖 (모델 좌표 {s_sim:.0f} mm) — 움직이지 않습니다")
            return False
        ok = _check(free, _waypoints(np.r_[s_sim / 1000.0, np.radians(q_now)], s_sim, rows), "레일 도착 후 팔 이동 + 삽입")
        if on_feedback is not None:
            on_feedback(q_now)                   # free() 가 qpos 를 마지막 검사 자세에 둔다 → 미리보기를 실제 자세로
        if not ok:
            return False
    _say(f"레일 MOVE {s_mm:.3f} → DONE 대기")
    play.request(f"RAIL_START {s_mm:.3f}")
    play.request("RAIL_WAIT")
    if on_rail is not None:
        on_rail(s_sim)
    _say(f"팔 pre-place: {np.round(rows[0], 1).tolist()}")
    skills._move_real(arm, rows[0], on_feedback, speed_deg_s, name="pre-place")
    _say(f"삽입 {len(rows) - 1} 행을 한 경로로 (중간 정지 없음)")
    skills._move_real(arm, rows[1:], on_feedback, speed_deg_s, name="삽입")
    _say(f"도착: 실측 관절 {np.round(arm.read(), 1).tolist()} deg")
    return True


def _exec_real_arm_first(arm, s_mm, rows, s_sim, now_sim, q_now, on_feedback, speed_deg_s, on_rail, free, calib) -> bool:
    """팔 먼저: 지금 레일 (모델 좌표 now_sim) 에서 pre-place → 삽입을 다 한 뒤 레일을 s 로. 검사는 레일 이동 구간까지 본다."""
    import play

    if on_rail is not None:
        on_rail(now_sim)
    if free is not None:
        align_model(free, calib)
        if not (0 <= s_sim <= 1000 and 0 <= now_sim <= 1000):
            _say(f"시뮬 검사 불가: 모델 레일 범위 밖 (지금 {now_sim:.0f}, 목표 {s_sim:.0f} mm) — 움직이지 않습니다")
            return False
        ok = _check(free, _arm_first_waypoints(np.r_[now_sim / 1000.0, np.radians(q_now)], s_sim, rows), "팔 이동 + 삽입 → 레일 이동")
        if on_feedback is not None:
            on_feedback(q_now)
        if not ok:
            return False
    _say(f"팔 먼저 (레일 그대로): pre-place {np.round(rows[0], 1).tolist()}")
    skills._move_real(arm, rows[0], on_feedback, speed_deg_s, name="pre-place")
    _say(f"삽입 {len(rows) - 1} 행을 한 경로로 (중간 정지 없음)")
    skills._move_real(arm, rows[1:], on_feedback, speed_deg_s, name="삽입")
    _say(f"레일 MOVE {s_mm:.3f} → DONE 대기")
    play.request(f"RAIL_START {s_mm:.3f}")
    play.request("RAIL_WAIT")
    if on_rail is not None:
        on_rail(s_sim)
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
