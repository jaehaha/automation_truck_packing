"""manager/cycle.py 자체 검사 — 팔·카메라·아두이노 없이 돈다:

    ~/miniconda3/envs/capstone2/bin/python test/cycle/test_cycle.py

실제 manager/cycle.json · loaded.json 은 건드리지 않는다 (임시 폴더의 예시 설정 사용).
  1) 비어 있는 설정이면 시작하지 않고 확정할 것을 나열하는지
  2) 가짜 장치로 적재·하차의 동작 순서 (레일·팔·align·흡착) 와 loaded 기록
  3) 흡착 전에 멈춰야 하는 경우, 흡착 뒤 오류에서 기록이 남지 않는지
  4) 시뮬 (Robot.sim) 로 적재 3개 → 하차 3개
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "manager"), str(ROOT / "modules" / "arm")]
import cycle     # noqa: E402
import skills    # noqa: E402

TMP = Path(tempfile.mkdtemp())
EXAMPLE = {   # 검사용 값 — 실물 값이 아니다
    "rail_offset_mm": 100, "move_rail_with_arm": True, "grip_settle_s": 0, "release_settle_s": 0,
    "buffer": {"rail_mm": 0, "wait_s": 0},
    "motions": {"low": [[-2.9, 20.0, -40.0, 0.0, 20.0, 0.0], [-2.9, 41.0, -78.9, 0.0, 47.8, 0.0]]},
    "slots": {"A1": {"x_mm": 700, "place": "low", "view": [[-2.9, 30.0, -60.0, 0.0, 30.0, 0.0]]},
              "A2": {"x_mm": 540, "place": "low", "view": [[-2.9, 30.0, -60.0, 0.0, 30.0, 0.0]]},
              "B1": {"x_mm": 700, "place": [[10.0, 41.0, -78.9, 0.0, 47.8, 0.0]], "view": "low"}},
    "assign": {"0": "A1", "6": "A2", "12": "B1", "3": None},
    "unload_drop": {"rail_mm": 50, "place": [[-2.8, 3.2, -66.0, 0.0, 66.8, 0.0]], "clear_wait_s": 0},
}


def config(**changes):
    path = TMP / f"cycle_{len(list(TMP.iterdir()))}.json"
    path.write_text(json.dumps({**EXAMPLE, **changes}), encoding="utf-8")
    return cycle.Config(path)


class FakeRig:
    real = False

    def __init__(self, incoming=(), fail_at=None):
        self.incoming, self.log, self.fail_at = list(incoming), [], fail_at

    def _do(self, entry):
        self.log.append(entry)
        if self.fail_at is not None and len(self.log) == self.fail_at:
            raise skills.MotionFault("가짜 오류")

    def rows(self, rows, name):               self._do(f"rows {name} x{len(rows)}")
    def approach_to_buffer(self):             self._do("approach")
    def travel(self, rail_mm, rows, together): self._do(f"travel {rail_mm:g} x{len(rows)} {'동시' if together else '순차'}")
    def suction(self, on):                    self._do(f"suction {'ON' if on else 'OFF'}")
    def sleep(self, seconds):                 pass

    def align(self, expect_id, wait_s):
        if expect_id is None:
            if not self.incoming:
                raise skills.NoMarker("마커 없음")
            expect_id = self.incoming.pop(0)
        self._do(f"align {expect_id}")
        return expect_id


def loaded_file():
    return cycle.Loaded(TMP / f"loaded_{len(list(TMP.iterdir()))}.json")


def expect_error(fn, text):
    try:
        fn()
    except (cycle.CycleError, skills.MotionFault) as error:
        assert text in str(error), f"{text!r} 가 없음: {error}"
        return
    raise AssertionError(f"오류가 나야 한다: {text}")


def main():
    # 1) 배포된 설정 (전부 null) 은 시작을 막는다
    shipped = cycle.Config()
    problems = shipped.problems("pack", real=False)
    assert any("rail_offset_mm" in p for p in problems) and any("assign" in p for p in problems), problems
    expect_error(lambda: cycle.require(problems, "적재"), "확정할 것")
    assert any("unload_drop.rail_mm" in p for p in shipped.problems("unload", [], real=False))
    print(f"1) 빈 설정: 적재 {len(problems)}개 · 하차 {len(shipped.problems('unload', [], real=False))}개 미확정으로 시작 거부")

    # 2) 순서
    cfg, loaded, rig = config(), loaded_file(), FakeRig([0, 12])
    assert cfg.problems("pack", real=False) == [], cfg.problems("pack", real=False)
    assert cycle.pack(rig, cfg, loaded) == 2
    back = f"x{len(skills.APPROACH_TO_BUFFER_PATH_DEG)}"   # 관측 자세에서 이동 자세로 되돌아가는 행 수 (approach 경로 길이)
    one = ["approach", "align 0", "suction ON", f"travel 600 {back} 동시", "rows place A1 x2", "suction OFF", "travel 0 x2 동시"]
    assert rig.log[:8] == ["travel 0 x1 동시", *one], rig.log[:8]
    assert rig.log[8:15] == ["approach", "align 12", "suction ON", f"travel 600 {back} 동시", "rows place B1 x1", "suction OFF",
                             "travel 0 x1 동시"], rig.log[8:15]
    assert rig.log[15:] == ["approach", f"rows 이동 자세 {back}"], rig.log[15:]      # 마커 없음 → 이동 자세로 끝
    assert loaded.boxes == {0: "A1", 12: "B1"}
    print("2) 적재 순서 OK:", " → ".join(one))

    rig = FakeRig()
    assert cfg.problems("unload", loaded.boxes.values(), real=False) == []
    assert loaded.unload_order() == [0, 12]                                     # 하차 순서 0 (ID 0) → 2 (ID 12)
    assert cycle.unload(rig, cfg, loaded) == 2
    first = ["travel 600 x1 동시", "rows view A1 x1", "align 0", "suction ON", "travel 50 x2 동시", "rows unload_drop x1",
             "suction OFF", "rows 이동 자세 x1"]
    assert rig.log[:9] == ["rows 이동 자세 x1", *first], rig.log[:9]
    assert rig.log[9:12] == ["travel 600 x1 동시", "rows view B1 x2", "align 12"], rig.log[9:12]
    assert loaded.boxes == {} and json.loads(loaded.path.read_text())["loaded"] == {}
    print("   하차 순서 OK:", " → ".join(first))

    rig = FakeRig([0])
    cycle.pack(rig, config(move_rail_with_arm=False), loaded_file())
    assert f"travel 600 {back} 순차" in rig.log
    # 되돌아가는 길: place 행을 거꾸로 (마지막 행 제외) + mv_pos
    back = cycle._back(cfg.rows("low"))
    assert np.allclose(back[0], EXAMPLE["motions"]["low"][0]) and np.allclose(back[1], skills.MV_POS_DEG)

    # 3) 흡착 전에 멈춘다 / 흡착 뒤 오류는 기록하지 않는다
    for incoming, text, prior in (([3], "자리가 지정되지", {}), ([24], "자리가 지정되지", {}), ([99], "boxTable.json 에 없", {}),
                                  ([0], "이미", {0: "A1"}), ([6], "이미 다른 상자", {7: "A2"})):
        loaded, rig = loaded_file(), FakeRig(incoming)
        for k, v in prior.items():
            loaded.add(k, v)
        expect_error(lambda: cycle.pack(rig, cfg, loaded), text)
        assert "suction ON" not in rig.log and loaded.boxes == prior, (rig.log, loaded.boxes)
    loaded, rig = loaded_file(), FakeRig([0], fail_at=6)                         # place 재생 중 오류 (흡착 ON 뒤)
    expect_error(lambda: cycle.pack(rig, cfg, loaded), "가짜 오류")
    assert rig.log[-1].startswith("rows place") and "suction OFF" not in rig.log and loaded.boxes == {}
    loaded = loaded_file()
    loaded.add(0, "A1")
    rig = FakeRig(fail_at=5)                                                     # 하차: 흡착 ON 직후 이동 중 오류
    expect_error(lambda: cycle.unload(rig, cfg, loaded), "가짜 오류")
    assert "suction OFF" not in rig.log and loaded.boxes == {0: "A1"}
    bad = config(slots={**EXAMPLE["slots"], "A1": {"x_mm": 2000, "place": [[0, -5, 0, 0, 0, 0]], "view": None}})
    text = "\n".join(bad.problems("pack", real=False) + bad.problems("unload", ["A1"], real=False))
    assert "레일 범위" in text and "관절 한계" in text and "slots.A1.view: 미확정" in text, text
    assert any("함께 지정" in p for p in config(assign={"0": "A1", "1": "A1"}).problems("pack", real=False))
    print("3) 모르는 마커·자리 없음·중복은 흡착 전에 멈춤, 흡착 뒤 오류는 기록 안 함, 잘못된 값 검사 OK")

    # 4) 시뮬
    from robot import Robot
    from stacking import Stacker
    s = Stacker([1])
    robot = Robot.sim(s.m, s.d)
    skills_follow = robot.follow
    robot.follow = lambda waypoints, speed=1.0, box_follow=None: skills_follow(waypoints, speed=1e4, box_follow=box_follow)
    state = TMP / "loaded_sim.json"
    assert cycle.run_sim(robot, "pack", config=cfg.path, loaded_path=state) == 3
    assert cycle.Loaded(state).boxes == {0: "A1", 6: "A2", 12: "B1"}
    assert abs(robot.state().rail) < 1e-9 and np.allclose(np.degrees(robot.state().q), skills.MV_POS_DEG)
    assert cycle.run_sim(robot, "unload", config=cfg.path, loaded_path=state) == 3
    assert cycle.Loaded(state).boxes == {}
    assert abs(robot.state().rail - 0.05) < 1e-9 and np.allclose(np.degrees(robot.state().q), skills.MV_POS_DEG)
    print("4) 시뮬: 적재 3개 → 하차 3개 완료, 끝 자세 = 이동 자세")

    # 5) 실물 경로 (RealRig) — 가짜 팔, 가짜 GUI 응답. 레일을 먼저 출발시키고 팔을 움직인 뒤 레일 도착을 기다리는지
    import play

    class FakeArm:
        def __init__(self):
            self.q = np.array(skills.MV_POS_DEG, float)
        def ready(self):      return self.q.copy()
        def read(self):       return self.q.copy()
        def command(self, q): self.q = np.array(q, float)
        def hold(self):       pass

    events = []
    real_move, real_align, real_request = skills._move_real, skills.align_real, play.request
    skills._move_real = lambda arm, goal, on_feedback=None, speed_deg_s=30.0, name="": (
        events.append(f"arm {name}"), arm.command(goal))[0]
    skills.align_real = lambda arm, on_feedback=None, speed_deg_s=30.0, expect_id=None, wait_s=0.0: (
        events.append(f"align expect={expect_id} wait={wait_s:g}"), 6 if expect_id is None else expect_id)[1]
    play.request = lambda command: events.append(command)
    try:
        rig = cycle.RealRig(FakeArm(), speed_deg_s=30.0, on_rail=lambda mm: events.append(f"shown {mm:g}"))
        loaded = loaded_file()
        assert cycle.pack(rig, cfg, loaded, max_boxes=1) == 1 and loaded.boxes == {6: "A2"}
        grip = events.index("SUCTION ON")
        assert events[grip - 1] == "align expect=None wait=0"
        n = len(skills.APPROACH_TO_BUFFER_PATH_DEG)
        moves = [f"arm 이동 {i}/{n}" for i in range(1, n + 1)]
        assert events[grip + 1:grip + 4 + n] == ["RAIL_START 440.000", *moves, "RAIL_WAIT", "shown 440"], events[grip + 1:grip + 4 + n]
        assert events[grip + 4 + n:grip + 7 + n] == ["arm place A2 1/2", "arm place A2 2/2", "SUCTION OFF"], events[grip + 4 + n:grip + 7 + n]
        events.clear()
        assert cycle.unload(rig, cfg, loaded) == 1 and loaded.boxes == {}
        assert "align expect=6 wait=2" in events and events.index("SUCTION ON") < events.index("RAIL_START 50.000")
    finally:
        skills._move_real, skills.align_real, play.request = real_move, real_align, real_request
    print("5) 실물 경로: 흡착 ON → 레일 출발 → 팔 이동 → 레일 도착 대기 → place → 흡착 OFF, 하차는 그 상자의 마커 ID 만 align")

    # 6) align_real: 기다려도 마커가 없으면 NoMarker (팔은 안 움직임), 맞추는 도중 놓치면 NoMarker 가 아닌 오류
    import cv2
    sys.path.insert(0, str(ROOT / "modules" / "camera" / "using"))
    import aruco_utils as au
    import devices

    class Capture:
        def __init__(self, frames_with_marker):
            self.left = frames_with_marker
        def read(self):
            self.left -= 1
            return True, (marker if self.left >= 0 else blank)
        def release(self): pass

    saved = json.loads(skills.TARGET_MARKER.read_text(encoding="utf-8"))
    width, height = saved["image_size"]
    blank = np.full((height, width, 3), 128, np.uint8)
    marker = blank.copy()
    tile = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(au.DICTIONARY, 7, 160), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    marker[100:340, 200:440] = tile[..., None]
    moves = []
    patched = (devices.resolve, devices.open_capture, skills._move_real)
    devices.resolve = lambda key: "가짜 장치"
    skills._move_real = lambda arm, goal, *a, **k: (moves.append(goal), arm.command(goal))
    try:
        devices.open_capture = lambda *a, **k: Capture(0)
        try:
            skills.align_real(FakeArm(), wait_s=0.5)
            raise AssertionError("NoMarker 가 나야 한다")
        except skills.NoMarker:
            assert not moves                                    # 팔은 움직이지 않았다
        devices.open_capture = lambda *a, **k: Capture(10)       # 처음에는 보이다가 맞추는 도중 사라짐
        try:
            skills.align_real(FakeArm(), wait_s=0.5)
            raise AssertionError("오류가 나야 한다")
        except skills.NoMarker:
            raise AssertionError("도중에 놓친 것이 '상자 없음' 으로 처리된다")
        except skills.MotionFault as fault:
            assert "놓쳤습니다" in str(fault) and moves, fault
        devices.open_capture = lambda *a, **k: Capture(10 ** 9)
        try:
            skills.align_real(FakeArm(), expect_id=3, wait_s=0.3)   # 보이는 것은 ID 7 뿐
            raise AssertionError("NoMarker 가 나야 한다")
        except skills.NoMarker as reason:
            assert "ID3" in str(reason) and "[7]" in str(reason), reason
    finally:
        devices.resolve, devices.open_capture, skills._move_real = patched
    print("6) align_real: 마커 없음 → NoMarker (팔 정지), 도중에 놓침 → 오류, 다른 ID 는 따라가지 않음")
    print("OK")


if __name__ == "__main__":
    main()
