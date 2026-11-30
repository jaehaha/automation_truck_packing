"""BoxTable: 프레임워크가 가진 유일한 장면 정보.
  id -> {size, current, goal, state}

MarkerTable: 카메라가 읽은 ArUco 마커 ID -> 상자의 하차 순서·크기 (boxTable.json).
  info = MarkerTable.load().lookup(13)      # unload_order=2, size_index=3, size_m=(L, W, H) 또는 None
  python manager/boxes.py 13                # 명령줄에서 확인

state 는 {'pending', 'placed', 'failed'}. placed 된 상자들의 goal 이 다음 상자의 장애물이 된다.

../pipeline/details_by_modules/unified.md §2 참고.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class BoxEntry:
    size: tuple[float, float, float]            # L, W, H (m)
    current: np.ndarray | None = None           # 월드 좌표
    goal: np.ndarray | None = None              # 월드 좌표
    size_xyz: tuple[float, float, float] | None = None   # 놓인 방향 (x, y, z 길이)
    state: str = "pending"                      # pending / placed / failed


@dataclass
class BoxTable:
    boxes: dict[str, BoxEntry] = field(default_factory=dict)

    def add(self, box_id: str, size: tuple[float, float, float]):
        self.boxes[box_id] = BoxEntry(size=size)

    def ids(self) -> list[str]:
        return list(self.boxes.keys())

    def remaining(self) -> list[str]:
        return [i for i, b in self.boxes.items() if b.state == "pending"]

    def placed(self) -> list[str]:
        return [i for i, b in self.boxes.items() if b.state == "placed"]

    def set_current(self, box_id: str, current):
        self.boxes[box_id].current = np.asarray(current, float)

    def set_goal(self, box_id: str, goal, size_xyz=None):
        self.boxes[box_id].goal = np.asarray(goal, float)
        if size_xyz is not None:
            self.boxes[box_id].size_xyz = tuple(size_xyz)

    def done(self, box_id: str):
        """실행 완료 신호: current <- goal, state=placed."""
        b = self.boxes[box_id]
        b.current = b.goal
        b.state = "placed"

    def fail(self, box_id: str):
        self.boxes[box_id].state = "failed"

    def remove(self, box_id: str):
        """UnPacking 완료: 버퍼로 꺼낸 상자를 표에서 제거."""
        self.boxes.pop(box_id, None)

    def __getitem__(self, box_id: str) -> BoxEntry:
        return self.boxes[box_id]


# ============================================================ 마커 ID -> 상자 정보
MARKER_TABLE_PATH = Path(__file__).resolve().parent / "boxTable.json"


@dataclass(frozen=True)
class MarkerBox:
    marker_id: int
    unload_order: int                              # 하차 순서 (= marker_id // 5). 0 이 가장 먼저 내린다
    size_index: int                                # 크기 종류 (= marker_id % 5)
    size_m: tuple[float, float, float] | None      # L, W, H (m). boxTable.json 에 아직 안 채웠으면 None


@dataclass
class MarkerTable:
    """boxTable.json: 마커 ID -> {unload_order, size_index}, 크기 종류 -> 정확한 크기."""
    markers: dict[int, dict]
    sizes: dict[int, tuple[float, float, float] | None]

    @staticmethod
    def load(path: str | Path = MARKER_TABLE_PATH) -> "MarkerTable":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        sizes = {}
        for k, v in d["sizes"].items():
            mm = v.get("size_mm")
            if mm is not None and len(mm) != 3:
                raise ValueError(f"{path}: sizes.{k}.size_mm 은 [가로, 세로, 높이] 세 값이어야 한다: {mm}")
            sizes[int(k)] = None if mm is None else tuple(float(x) / 1000.0 for x in mm)
        markers = {int(k): v for k, v in d["markers"].items()}
        for mid, v in markers.items():
            if v["size_index"] not in sizes:
                raise ValueError(f"{path}: 마커 {mid} 의 size_index {v['size_index']} 가 sizes 에 없다")
        return MarkerTable(markers=markers, sizes=sizes)

    def lookup(self, marker_id: int) -> MarkerBox:
        """카메라가 읽은 마커 ID -> 하차 순서·크기. 표에 없는 ID 는 KeyError."""
        marker_id = int(marker_id)
        if marker_id not in self.markers:
            raise KeyError(f"마커 ID {marker_id} 는 boxTable.json 에 없다 (등록된 ID: 0~{max(self.markers)})")
        m = self.markers[marker_id]
        return MarkerBox(marker_id, int(m["unload_order"]), int(m["size_index"]), self.sizes[m["size_index"]])

    def get(self, marker_id: int) -> MarkerBox | None:
        """lookup 과 같지만 표에 없는 ID 는 None (다른 마커가 화면에 섞여 보일 때)."""
        return self.lookup(marker_id) if int(marker_id) in self.markers else None

    def by_unload_order(self, marker_ids: Iterable[int]) -> list[MarkerBox]:
        """보이는 마커들을 하차 순서대로 정렬 (표에 없는 ID 는 뺀다)."""
        found = [b for b in (self.get(i) for i in marker_ids) if b is not None]
        return sorted(found, key=lambda b: (b.unload_order, b.marker_id))


if __name__ == "__main__":
    import sys
    table = MarkerTable.load()
    for arg in sys.argv[1:] or [str(i) for i in sorted(table.markers)]:
        b = table.lookup(int(arg))
        size = "미입력" if b.size_m is None else " x ".join(f"{v * 1000:g}" for v in b.size_m) + " mm"
        print(f"마커 {b.marker_id:2d}: 하차 순서 {b.unload_order}, 크기 종류 {b.size_index} ({size})")
