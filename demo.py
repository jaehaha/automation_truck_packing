"""데모 — manager/sequence/moves_tmp.json 의 상자 흡착점을 차례대로 돈다.

구조 (생산자·소비자):
  계획 풀  : 모든 점의 IK (planner.plan: 레일 s + 삽입 관절 행) 를 팔과 상관없이 병렬로 미리 푼다 (multiprocessing, 순서 유지).
  팔       : 앞에서부터 풀린 점을 큐에서 꺼내 reset → XYZ 이동. 아직 안 풀렸으면 풀릴 때까지 기다린다.
상자마다  reset (레일 0 + 팔 mv_pos = 통합 제어 reset, skills.reset) → XYZ 이동 (goto_xyz.exec_*) 를 반복하고 마지막에 reset.

좌표: moves_tmp.json 의 grasp_m 은 로봇 좌표 (m) = 월드 − robot_origin (manager/sequence/moves.json 의 frame 설명).
      XYZ 는 월드 mm 이므로 월드 = grasp_m + ROBOT_ORIGIN_M 으로 바꿔 넘긴다.

GUI: 메인 화면 '데모' (장치 연결 → 실물 연동 → reset → 데모) 또는 통합 제어 '▶ 데모'. 터미널: python demo.py --sim
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "manager"), str(ROOT / "modules" / "arm"), str(ROOT / "modules" / "arm" / "ik" / "xyz")]
import goto_xyz                                  # noqa: E402
import planner                                   # noqa: E402
import skills                                    # noqa: E402

MOVES_PATH = ROOT / "manager" / "sequence" / "moves_tmp.json"
ROBOT_ORIGIN_M = (0.21, 0.28, 0.672)             # moves.json robot_origin_world_m (파일에 있으면 그 값을 쓴다)
PLAN_WORKERS = 4                                 # 동시에 푸는 점 수 (점 하나 2 ~ 3 s, 팔 동작이 훨씬 느리다)
PREFIX = "[demo] "


def _say(text):
    print(PREFIX + text, flush=True)


def load_targets(path=MOVES_PATH):
    """→ [(상자 id, X, Y, Z) …] 월드 mm, 파일 순서."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ox, oy, oz = data.get("robot_origin_world_m", ROBOT_ORIGIN_M)
    return [(box["id"], *[(g + o) * 1000.0 for g, o in zip(box["grasp_m"], (ox, oy, oz))])
            for box in data["boxes"]]


# ------------------------------------------------------------ 계획 풀 (생산자)
def _plan_one(job):
    """작업 프로세스: (id, X, Y, Z, calib) → (id, plan 또는 None, 로그 줄)."""
    box, X, Y, Z, calib = job
    log = []
    plan = planner.plan(X, Y, Z, calib, log)
    return box, plan, log


class PlanQueue:
    """targets 의 IK 를 순서대로 병렬로 풀어 두고, next() 로 앞에서부터 하나씩 꺼낸다 (안 풀렸으면 기다림)."""

    def __init__(self, targets, calib):
        self.pool = mp.get_context("fork").Pool(min(PLAN_WORKERS, len(targets)))
        self.results = self.pool.imap(_plan_one, [(box, X, Y, Z, calib) for box, X, Y, Z in targets])
        _say(f"IK 계획 시작: {len(targets)} 점을 {self.pool._processes} 개 프로세스로 미리 푼다")

    def next(self):
        """→ (id, plan 또는 None). 풀릴 때까지 기다린다."""
        box, plan, log = next(self.results)
        for line in log:
            _say(f"{box}: {line.strip()}")
        if plan is None:
            _say(f"{box}: 해 없음 (레일 창 밖이거나 삽입 경로가 안 풀림)")
        return box, plan

    def close(self):
        self.pool.terminate()
        self.pool.join()


# ------------------------------------------------------------ 시뮬
def run_sim(robot, speed: float = 0.3, free=None, path=MOVES_PATH) -> bool:
    """robot = Robot.sim. speed 는 Robot.follow 배율. 한 점이라도 실패하면 거기서 멈춘다."""
    targets = load_targets(path)
    queue = PlanQueue(targets, planner.SIM_CALIB)
    try:
        for n, (box, X, Y, Z) in enumerate(targets, start=1):
            _say(f"{n}/{len(targets)} {box}: reset")
            skills.reset(robot, speed)
            _say(f"{n}/{len(targets)} {box}: XYZ ({X:.0f}, {Y:.0f}, {Z:.0f}) — 계획 대기")
            _, plan = queue.next()
            if plan is None or not goto_xyz.exec_sim(robot, plan, speed, free=free):
                _say(f"{box} 에서 멈춤 (해 없음 / 충돌 검사 실패)")
                return False
        _say("마지막: reset")
        skills.reset(robot, speed)
        _say("끝")
        return True
    finally:
        queue.close()


# ------------------------------------------------------------ 실물
def run_real(channel, on_feedback=None, speed_deg_s: float = 30.0, on_rail=None, free=None, path=MOVES_PATH) -> bool:
    """팔은 한 번 enable 한 채로 전부 돈다. 레일·reset 은 test_play 와 같은 [PLAY] 요청으로 GUI 가 보낸다."""
    import test_play
    from arm import real_arm_session

    def home(arm):
        """통합 제어 reset (skills.reset) 과 같이 레일 0 과 팔 mv_pos 를 동시에."""
        test_play._request("RAIL_START 0.000")
        skills.reset_real(arm, on_feedback=on_feedback, speed_deg_s=speed_deg_s)
        test_play._request("RAIL_WAIT")
        if on_rail is not None:
            on_rail(0.0)

    targets = load_targets(path)
    calib = planner.load_calib()
    queue = PlanQueue(targets, calib)
    try:
        with real_arm_session(channel, speed_deg_s) as arm:
            for n, (box, X, Y, Z) in enumerate(targets, start=1):
                _say(f"{n}/{len(targets)} {box}: reset")
                home(arm)
                _say(f"{n}/{len(targets)} {box}: XYZ ({X:.0f}, {Y:.0f}, {Z:.0f}) — 계획 대기")
                _, plan = queue.next()
                if plan is None or not goto_xyz.exec_real_arm(arm, X, plan, on_feedback, speed_deg_s, on_rail, free, calib):
                    _say(f"{box} 에서 멈춤 (해 없음 / 자세 불량 / 충돌 검사 실패) — 팔은 그 자리에 선다")
                    return False
            _say("마지막: reset")
            home(arm)
        _say("끝")
        return True
    finally:
        queue.close()


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="MuJoCo 뷰어에서 시뮬")
    ap.add_argument("--speed", type=float, default=30.0, help="팔 속도 deg/s (시뮬은 follow 배율 ×30)")
    ap.add_argument("--moves", default=str(MOVES_PATH))
    a = ap.parse_args()
    for box, X, Y, Z in load_targets(a.moves):
        _say(f"{box}: X {X:.1f} Y {Y:.1f} Z {Z:.1f} mm")
    if not a.sim:
        _say("--sim 없음: 목록만 출력 (실물은 GUI 메인 화면 '데모' 로)")
        return
    import time
    import mujoco
    import mujoco.viewer
    from robot import Robot
    from stacking import READY, Stacker, set_view

    st = Stacker([1]); st.d.qpos[:] = READY; mujoco.mj_forward(st.m, st.d)
    with mujoco.viewer.launch_passive(st.m, st.d) as v:
        set_view(v.cam)
        robot = Robot.sim(st.m, st.d, on_step=v.sync)
        run_sim(robot, a.speed / 30.0, free=st.free, path=a.moves)
        while v.is_running():
            v.sync(); time.sleep(0.05)


if __name__ == "__main__":
    main()
