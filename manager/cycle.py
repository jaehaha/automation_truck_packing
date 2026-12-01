"""적재 (pack) · 하차 (unload) 사이클 — 가르친 자세를 재생하고, 집는 순간만 마커 align 으로 맞춘다.

적재 (투입된 상자마다 반복, 마커가 wait_s 동안 안 보이면 끝):
  1 approach_to_buffer        skills.APPROACH_TO_BUFFER_PATH_DEG 를 한 행씩
  2 align                     손목 카메라 마커를 저장해 둔 모습으로 맞춘 뒤 접촉 → 마커 ID 로 상자·자리 결정
  3 흡착 ON
  4 이동 자세 + 레일          왔던 경로를 거꾸로 → mv_pos, 그동안 레일은 (자리 x - rail_offset) 으로
  5 자리의 place 행 재생      이동 자세 → 놓는 자세
  6 흡착 OFF                  → loaded.json 에 "마커 ID → 자리" 기록
  7 이동 자세 + 레일          place 행을 거꾸로 → mv_pos, 그동안 레일은 투입 위치로

하차 (loaded.json 의 상자를 하차 순서대로):
  1 레일                      (자리 x - rail_offset)
  2 자리의 view 행 재생       이동 자세 → 그 상자의 마커가 손목 카메라에 보이는 자세
  3 align (그 상자의 마커 ID 만)
  4 흡착 ON
  5 이동 자세 + 레일          view 행을 거꾸로 → mv_pos, 그동안 레일은 내려놓는 위치로
  6 unload_drop 의 place 행 재생
  7 흡착 OFF                  → loaded.json 에서 지움
  8 이동 자세                 place 행을 거꾸로 → mv_pos

값은 전부 manager/cycle.json 에서 읽는다 (무엇을 확정해야 하는지: manager/cycle.md).

  python manager/cycle.py check            # 아직 확정하지 않은 값 목록
  python manager/cycle.py loaded           # 지금 실려 있다고 기록된 상자

실행은 test play 와 같은 방식 (GUI 개발자 모드의 "적재 사이클" / "하차 사이클" 버튼):
  run_sim  — Robot.sim 하나로 전부 시뮬. 마커는 볼 수 없으므로 align 은 건너뛰고 ID 를 인자로 받는다.
  run_real — 팔은 이 프로세스가 PiPER CAN 으로, 레일·흡착은 GUI 에 `[PLAY] <요청>` 으로 (manager/test_play.py 와 같은 약속).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "modules" / "arm"))
sys.path.insert(0, str(HERE))

import skills                                      # noqa: E402
from arm import JOINT_HI, JOINT_LO                 # noqa: E402
from boxes import MarkerTable                      # noqa: E402

CONFIG_PATH = HERE / "cycle.json"
LOADED_PATH = HERE / "loaded.json"                 # 실물: 지금 실려 있는 상자 (마커 ID → 자리). 하차는 다른 날 할 수도 있다
LOADED_SIM_PATH = HERE / "loaded_sim.json"         # 시뮬은 따로 적는다 (실물 기록을 건드리지 않게)
RAIL_RANGE_MM = (0.0, 1000.0)


class CycleError(RuntimeError):
    """사이클을 시작할 수 없거나 (값 미확정) 이어 갈 수 없다 (모르는 마커 등). 팔은 그 자리에 둔다."""


# ============================================================ 설정
class Config:
    def __init__(self, path: str | Path = CONFIG_PATH):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text(encoding="utf-8"))

    def rows(self, value) -> np.ndarray | None:
        """place / view 값 → 관절 행 (n, 6) deg. 문자열이면 motions 에서 그 이름을 찾는다. 없으면 None."""
        if isinstance(value, str):
            value = self.d.get("motions", {}).get(value)
        return None if value is None else np.asarray(value, float)

    def slot_of(self, marker_id: int) -> str | None:
        return self.d.get("assign", {}).get(str(int(marker_id)))

    def slot_rail_mm(self, slot: str) -> float:
        return float(self.d["slots"][slot]["x_mm"]) - float(self.d["rail_offset_mm"])

    def _check_rows(self, where: str, value, problems: list[str]):
        if value is None:
            problems.append(f"{where}: 미확정 (null)")
            return
        if isinstance(value, str) and value not in self.d.get("motions", {}):
            problems.append(f"{where}: motions 에 {value!r} 가 없음")
            return
        rows = self.rows(value)
        if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows):
            problems.append(f"{where}: [J1..J6] 행의 목록이어야 함 (지금 모양 {rows.shape})")
            return
        lo, hi = np.degrees(JOINT_LO), np.degrees(JOINT_HI)
        for i, row in enumerate(rows, start=1):
            bad = np.flatnonzero((row < lo - 1e-6) | (row > hi + 1e-6))
            if len(bad):
                problems.append(f"{where}: {i}행 J{bad[0] + 1} = {row[bad[0]]:g}° 가 관절 한계 "
                                f"({lo[bad[0]]:g} ~ {hi[bad[0]]:g}°) 밖")

    def _check_rail(self, where: str, mm, problems: list[str]):
        if mm is None:
            problems.append(f"{where}: 미확정 (null)")
        elif not (RAIL_RANGE_MM[0] <= float(mm) <= RAIL_RANGE_MM[1]):
            problems.append(f"{where}: {float(mm):g} mm 가 레일 범위 ({RAIL_RANGE_MM[0]:g} ~ {RAIL_RANGE_MM[1]:g}) 밖")

    def _check_slot(self, slot: str, need: str, problems: list[str]):
        entry = self.d.get("slots", {}).get(slot)
        if entry is None:
            problems.append(f"slots.{slot}: 자리가 정의되지 않음")
            return
        if entry.get("x_mm") is None:
            problems.append(f"slots.{slot}.x_mm: 미확정 (null)")
        elif self.d.get("rail_offset_mm") is not None:
            self._check_rail(f"slots.{slot} 의 레일 (x_mm - rail_offset_mm)", self.slot_rail_mm(slot), problems)
        self._check_rows(f"slots.{slot}.{need}", entry.get(need), problems)

    def problems(self, mode: str, targets=None, real: bool = True) -> list[str]:
        """mode ('pack' / 'unload') 를 돌리는 데 필요한데 아직 없거나 잘못된 값들. 비어 있으면 시작해도 된다.

        targets: pack 은 검사할 마커 ID 들 (None 이면 자리가 지정된 마커 전부), unload 는 하차할 상자들의 자리 이름."""
        problems: list[str] = []
        if self.d.get("rail_offset_mm") is None:
            problems.append("rail_offset_mm: 미확정 (null)")
        if real:
            target = skills.TARGET_MARKER
            if not target.exists():
                problems.append(f"{target.name}: align 목표 마커가 없음 (GUI 키보드 모드에서 Shift)")
            elif "contact_q_deg" not in json.loads(target.read_text(encoding="utf-8")):
                problems.append(f"{target.name}: 접촉 자세가 없음 (컵을 마커에 댄 뒤 Ctrl+Shift) — 없으면 허공에서 흡착한다")
        if mode == "pack":
            self._check_rail("buffer.rail_mm", self.d.get("buffer", {}).get("rail_mm"), problems)
            assigned = {int(k): v for k, v in self.d.get("assign", {}).items() if v is not None}
            if targets is not None:
                for marker_id in targets:
                    if int(marker_id) not in assigned:
                        problems.append(f"assign.{int(marker_id)}: 자리 미지정 (null)")
                assigned = {k: v for k, v in assigned.items() if k in {int(i) for i in targets}}
            elif not assigned:
                problems.append("assign: 자리가 지정된 마커가 하나도 없음")
            for slot in sorted(set(assigned.values())):
                self._check_slot(slot, "place", problems)
            twice = {s for s in assigned.values() if list(assigned.values()).count(s) > 1}
            for slot in sorted(twice):
                ids = sorted(k for k, v in assigned.items() if v == slot)
                problems.append(f"assign: 자리 {slot} 에 마커 {ids} 가 함께 지정됨 (한 자리에 상자 하나)")
        elif mode == "unload":
            drop = self.d.get("unload_drop", {})
            self._check_rail("unload_drop.rail_mm", drop.get("rail_mm"), problems)
            self._check_rows("unload_drop.place", drop.get("place"), problems)
            for slot in sorted(set(targets or [])):
                self._check_slot(slot, "view", problems)
        else:
            raise ValueError(f"mode 는 'pack' 또는 'unload': {mode}")
        return problems


def require(problems: list[str], what: str):
    if problems:
        raise CycleError(f"{what} 을 시작할 수 없습니다 — manager/cycle.json 에서 확정할 것 {len(problems)}개:\n  - "
                         + "\n  - ".join(problems))


# ============================================================ 실려 있는 상자 기록
class Loaded:
    """마커 ID → 자리. 상자를 놓은 뒤에만 적고, 하차해 내려놓은 뒤에만 지운다."""

    def __init__(self, path: str | Path = LOADED_PATH):
        self.path = Path(path)
        self.boxes: dict[int, str] = {}
        if self.path.exists():
            self.boxes = {int(k): v for k, v in json.loads(self.path.read_text(encoding="utf-8"))["loaded"].items()}

    def _save(self):
        pending = self.path.with_suffix(".tmp")
        pending.write_text(json.dumps({"loaded": {str(k): v for k, v in sorted(self.boxes.items())}},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        pending.replace(self.path)

    def add(self, marker_id: int, slot: str):
        self.boxes[int(marker_id)] = slot
        self._save()

    def remove(self, marker_id: int):
        self.boxes.pop(int(marker_id), None)
        self._save()

    def unload_order(self) -> list[int]:
        """하차 순서 (boxTable.json 의 unload_order, 0 이 먼저). 표에 없는 ID 는 맨 뒤."""
        table = MarkerTable.load()
        known = [b.marker_id for b in table.by_unload_order(self.boxes)]
        return known + sorted(i for i in self.boxes if i not in known)


# ============================================================ 장치 (시뮬 / 실물 공통 모양)
class SimRig:
    """Robot.sim 으로 전부 시뮬. 손목 카메라 마커를 볼 수 없으므로 align 은 건너뛰고 ID 만 정한다."""
    real = False

    def __init__(self, robot, speed: float = 0.3, incoming=()):
        self.robot, self.speed = robot, speed
        self.incoming = list(incoming)     # 적재: 투입될 마커 ID 들 (다 쓰면 '마커 안 보임')

    def _follow(self, rows, rail_mm=None):
        state = self.robot.state()
        cur = np.r_[state.rail, state.q]
        rail_m = state.rail if rail_mm is None else rail_mm / 1000.0
        rows = [np.radians(r) for r in rows]
        n = max(len(rows), 1)
        # 레일은 팔 행 수에 맞춰 고르게 나눠 함께 움직인다
        way = [np.r_[cur[0] + (rail_m - cur[0]) * (i + 1) / n, r] for i, r in enumerate(rows)] or [np.r_[rail_m, cur[1:]]]
        self.robot.follow([cur, *way], speed=self.speed)

    def rows(self, rows, name):
        self._follow(rows)

    def approach_to_buffer(self):
        skills.approach_to_buffer(self.robot, self.speed)

    def align(self, expect_id, wait_s):
        if expect_id is None:
            if not self.incoming:
                raise skills.NoMarker("[시뮬] 투입할 마커 ID 를 다 썼습니다.")
            expect_id = self.incoming.pop(0)
        print(f"[시뮬] align 생략 (마커를 볼 수 없음) — 마커 ID{expect_id} 로 진행", flush=True)
        return int(expect_id)

    def travel(self, rail_mm, rows, together):
        if together:
            self._follow(rows, rail_mm)
        else:
            self._follow(rows)
            self._follow([], rail_mm)

    def suction(self, on):
        self.robot.suction.grip() if on else self.robot.suction.un_grip()

    def sleep(self, seconds):
        pass


class RealRig:
    """팔은 PiPER CAN (이미 enable 된 PiperArm), 레일·흡착은 GUI 가 가진 아두이노 연결로 (`[PLAY]` 요청)."""
    real = True

    def __init__(self, arm, on_feedback=None, speed_deg_s: float = 30.0, on_rail=None):
        import test_play
        self._request = test_play._request
        self.arm, self.on_rail = arm, on_rail
        self.kw = dict(on_feedback=on_feedback, speed_deg_s=speed_deg_s)

    def rows(self, rows, name):
        for i, row in enumerate(rows, start=1):
            skills._move_real(self.arm, row, name=f"{name} {i}/{len(rows)}", **self.kw)

    def approach_to_buffer(self):
        skills.approach_to_buffer_real(self.arm, **self.kw)

    def align(self, expect_id, wait_s):
        return skills.align_real(self.arm, expect_id=expect_id, wait_s=wait_s, **self.kw)

    def travel(self, rail_mm, rows, together):
        if not together:
            self.rows(rows, "이동")
        self._request(f"RAIL_START {rail_mm:.3f}")
        if together:
            self.rows(rows, "이동")       # 레일은 아두이노가 혼자 움직이고, 그동안 팔 이동
        self._request("RAIL_WAIT")
        if self.on_rail is not None:
            self.on_rail(rail_mm)

    def suction(self, on):
        self._request(f"SUCTION {'ON' if on else 'OFF'}")

    def sleep(self, seconds):
        time.sleep(seconds)


# ============================================================ 사이클
def _back(rows) -> list:
    """rows 의 마지막 행에 있는 팔을 왔던 길로 되돌려 이동 자세까지: 행을 거꾸로 (마지막 행 제외) + mv_pos."""
    return [*np.asarray(rows, float)[-2::-1], skills.MV_POS_DEG]


def _say(text):
    print(f"[사이클] {text}", flush=True)


def pack(rig, cfg: Config, loaded: Loaded, max_boxes: int | None = None) -> int:
    """투입되는 상자를 계속 적재. 마커가 buffer.wait_s 동안 안 보이면 이동 자세로 돌아가 끝낸다. 적재한 개수 반환."""
    d = cfg.d
    together = bool(d.get("move_rail_with_arm", True))
    buffer_mm, wait_s = float(d["buffer"]["rail_mm"]), float(d["buffer"].get("wait_s", 0))
    approach = skills.APPROACH_TO_BUFFER_PATH_DEG
    table = MarkerTable.load()
    count = 0
    _say(f"적재 시작 — 이동 자세, 레일 {buffer_mm:g} mm (투입 위치)")
    rig.travel(buffer_mm, [skills.MV_POS_DEG], together)
    while max_boxes is None or count < max_boxes:
        _say(f"{count + 1}번째 상자: approach_to_buffer")
        rig.approach_to_buffer()
        try:
            _say(f"align — 마커를 최대 {wait_s:g} s 기다림")
            marker_id = rig.align(None, wait_s)
        except skills.NoMarker as reason:
            _say(f"투입된 상자가 없습니다 ({reason}) — 이동 자세로 돌아가 끝냅니다")
            rig.rows(_back(approach), "이동 자세")
            break
        # ↓ 흡착을 켜기 전에 이 상자를 실어도 되는지 확인한다 (켠 뒤에 멈추면 상자를 든 채 서게 된다)
        slot = cfg.slot_of(marker_id)
        if table.get(marker_id) is None:
            raise CycleError(f"마커 ID{marker_id} 는 boxTable.json 에 없습니다 — 흡착하지 않고 멈춥니다.")
        if slot is None:
            raise CycleError(f"마커 ID{marker_id} 에 자리가 지정되지 않았습니다 (cycle.json assign) — 흡착하지 않고 멈춥니다.")
        if marker_id in loaded.boxes:
            raise CycleError(f"마커 ID{marker_id} 는 이미 {loaded.boxes[marker_id]} 에 실려 있다고 기록돼 있습니다 "
                             f"({loaded.path.name}) — 흡착하지 않고 멈춥니다.")
        if slot in loaded.boxes.values():
            raise CycleError(f"자리 {slot} 에는 이미 다른 상자가 실려 있다고 기록돼 있습니다 ({loaded.path.name}) — "
                             "흡착하지 않고 멈춥니다.")
        require(cfg.problems("pack", [marker_id], real=rig.real), f"마커 ID{marker_id} 적재")
        place = cfg.rows(d["slots"][slot]["place"])
        rail_mm = cfg.slot_rail_mm(slot)
        box = table.lookup(marker_id)
        _say(f"마커 ID{marker_id} (크기 종류 {box.size_index}, 하차 순서 {box.unload_order}) → 자리 {slot}, 레일 {rail_mm:g} mm")

        _say("흡착 ON")
        rig.suction(True)
        rig.sleep(float(d.get("grip_settle_s", 1.0)))
        _say(f"이동 자세로 + 레일 {rail_mm:g} mm")
        rig.travel(rail_mm, _back(approach), together)
        _say(f"자리 {slot} 로 (place {len(place)}행)")
        rig.rows(place, f"place {slot}")
        _say("흡착 OFF")
        rig.suction(False)
        rig.sleep(float(d.get("release_settle_s", 0.5)))
        loaded.add(marker_id, slot)
        count += 1
        _say(f"이동 자세로 + 레일 {buffer_mm:g} mm (투입 위치)")
        rig.travel(buffer_mm, _back(place), together)
    _say(f"적재 끝 — {count}개 적재, 실려 있는 상자 {len(loaded.boxes)}개")
    return count


def unload(rig, cfg: Config, loaded: Loaded, max_boxes: int | None = None) -> int:
    """loaded 에 기록된 상자를 하차 순서대로 내려놓는다. 하차한 개수 반환."""
    d = cfg.d
    together = bool(d.get("move_rail_with_arm", True))
    drop = d["unload_drop"]
    drop_mm, drop_rows = float(drop["rail_mm"]), cfg.rows(drop["place"])
    order = loaded.unload_order()[:max_boxes]
    _say(f"하차 시작 — 순서 (마커 ID): {order}")
    rig.rows([skills.MV_POS_DEG], "이동 자세")
    for n, marker_id in enumerate(order, start=1):
        slot = loaded.boxes[marker_id]
        view = cfg.rows(d["slots"][slot]["view"])
        rail_mm = cfg.slot_rail_mm(slot)
        _say(f"{n}/{len(order)} 마커 ID{marker_id} — 자리 {slot}, 레일 {rail_mm:g} mm")
        rig.travel(rail_mm, [skills.MV_POS_DEG], together)
        _say(f"상자 위 관측 자세로 (view {len(view)}행)")
        rig.rows(view, f"view {slot}")
        _say(f"align — 마커 ID{marker_id}")
        rig.align(marker_id, 2.0)
        _say("흡착 ON")
        rig.suction(True)
        rig.sleep(float(d.get("grip_settle_s", 1.0)))
        _say(f"이동 자세로 + 레일 {drop_mm:g} mm (내려놓는 위치)")
        rig.travel(drop_mm, [*view[::-1], skills.MV_POS_DEG], together)
        _say(f"내려놓는 자세로 (place {len(drop_rows)}행)")
        rig.rows(drop_rows, "unload_drop")
        _say("흡착 OFF")
        rig.suction(False)
        rig.sleep(float(d.get("release_settle_s", 0.5)))
        loaded.remove(marker_id)
        rig.rows(_back(drop_rows), "이동 자세")
        if n < len(order):
            rig.sleep(float(drop.get("clear_wait_s", 0)))      # 내려놓은 상자를 치울 시간
    _say(f"하차 끝 — {len(order)}개 하차, 남은 상자 {len(loaded.boxes)}개")
    return len(order)


# ============================================================ 실행 (GUI 가 부른다)
def run_sim(robot, mode: str, speed: float = 0.3, config=CONFIG_PATH, loaded_path=LOADED_SIM_PATH):
    """시뮬. 적재는 자리가 지정된 마커 전부가 ID 순서로 투입된다고 보고 돌린다 (이미 실린 것은 빼고)."""
    cfg, loaded = Config(config), Loaded(loaded_path)
    if mode == "pack":
        require(cfg.problems("pack", real=False), "적재 사이클 (시뮬)")
        incoming = sorted(int(k) for k, v in cfg.d["assign"].items() if v is not None and int(k) not in loaded.boxes)
        return pack(SimRig(robot, speed, incoming), cfg, loaded)
    require(cfg.problems("unload", loaded.boxes.values(), real=False), "하차 사이클 (시뮬)")
    return unload(SimRig(robot, speed), cfg, loaded)


def run_real(channel, mode: str, on_feedback=None, speed_deg_s: float = 30.0, on_rail=None,
             config=CONFIG_PATH, loaded_path=LOADED_PATH):
    """실물. 값이 다 확정됐는지 본 뒤에 팔을 enable 한다."""
    from arm import real_arm_session

    cfg, loaded = Config(config), Loaded(loaded_path)
    if mode == "pack":
        require(cfg.problems("pack"), "적재 사이클")
    else:
        if not loaded.boxes:
            _say(f"실려 있다고 기록된 상자가 없습니다 ({loaded.path.name})")
            return 0
        require(cfg.problems("unload", loaded.boxes.values()), "하차 사이클")
    with real_arm_session(channel, speed_deg_s) as arm:
        rig = RealRig(arm, on_feedback, speed_deg_s, on_rail)
        return pack(rig, cfg, loaded) if mode == "pack" else unload(rig, cfg, loaded)


def main(argv):
    command = argv[0] if argv else "check"
    cfg = Config()
    if command == "check":
        loaded = Loaded()
        ok = True
        for mode, ids in (("pack", None), ("unload", loaded.boxes.values())):
            problems = cfg.problems(mode, ids)
            ok = ok and not problems
            print(f"[{mode}] " + ("확정할 것 없음" if not problems else f"확정할 것 {len(problems)}개"))
            for p in problems:
                print(f"  - {p}")
        unassigned = sorted(int(k) for k, v in cfg.d.get("assign", {}).items() if v is None)
        if unassigned:
            print(f"[참고] 자리가 없는 마커 {len(unassigned)}개: {unassigned} — 이 상자가 투입되면 흡착하지 않고 멈춘다")
        if not loaded.boxes:
            print("[참고] 실려 있다고 기록된 상자가 없어 하차용 view 행은 검사하지 않았다")
        return 0 if ok else 1
    if command == "loaded":
        loaded = Loaded()
        print(f"{loaded.path.name}: {len(loaded.boxes)}개" + ("" if loaded.boxes else " (없음)"))
        for marker_id in loaded.unload_order():
            print(f"  마커 ID{marker_id} → 자리 {loaded.boxes[marker_id]}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
