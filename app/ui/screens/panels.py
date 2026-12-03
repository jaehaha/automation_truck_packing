"""통합 제어 화면을 이루는 패널 믹스인들 — arm/sim · camera · rail · suction · keyboard · XYZ.

각 믹스인은 Screen 서브클래스에 섞여 쓰이며 self.put / self.runner / self.devices / self.nav 를 쓴다.
"""
from __future__ import annotations

import json
import math
from collections import deque
import subprocess
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QInputDialog,
                               QMenu, QMessageBox, QVBoxLayout, QWidget)

from app.core import simjob
from app.core.devices import CAMERA_ROLES, arduino_port
from app.core.jobs import python_argv
from app.core.serial_link import LINK, _load_rail, release_link
from app.paths import ARM_MAX_SPEED_DEG_S, KB_STORAGE, KB_TARGET_MARKER, ROOT, XYZ_ORIGIN_WORLD_MM
from app.ui.widgets import BlockButton, BlockRow, Card, ImageView, KeyPad, button, hbox, label, line_edit, set_class
from modules.camera.using import devices as camdev


def _float(text: str):
    try:
        return float(text)
    except ValueError:
        return None


class SimView(ImageView):
    """MuJoCo 미리보기 — 마우스로 시점 조정. 시점이 바뀌면 on_view(view dict 또는 None=기본, done) 를 부른다."""

    def __init__(self, placeholder, on_view):
        super().__init__(placeholder)
        self._on_view = on_view
        self._view = json.loads(json.dumps(simjob.DEFAULT_VIEW))
        self._drag = None
        self._last_sent = 0.0

    def _emit(self, done):
        now = time.monotonic()
        if done or now - self._last_sent > 0.05:   # 드래그 중엔 20 Hz 로만 파일을 쓴다
            self._last_sent = now
            self._on_view(self._view, done)

    def mousePressEvent(self, event):
        self._drag = (event.button(), event.position())

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return
        button, last = self._drag
        dx, dy = event.position().x() - last.x(), event.position().y() - last.y()
        self._drag = (button, event.position())
        v = self._view
        if button == Qt.LeftButton:
            v["azimuth"] -= 0.4 * dx
            v["elevation"] = max(-89.0, min(89.0, v["elevation"] - 0.4 * dy))
        else:   # 오른쪽·가운데 드래그: 화면과 평행하게 lookat 이동
            az, el = math.radians(v["azimuth"]), math.radians(v["elevation"])
            fwd = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
            right = (math.sin(az), -math.cos(az), 0.0)
            up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0])
            k = v["distance"] * 0.002
            v["lookat"] = [p - k * (dx * r - dy * u) for p, r, u in zip(v["lookat"], right, up)]
        self._emit(False)

    def mouseReleaseEvent(self, event):
        if self._drag is not None:
            self._drag = None
            self._emit(True)

    def wheelEvent(self, event):
        self._view["distance"] = max(0.2, min(10.0, self._view["distance"] * 0.9 ** (event.angleDelta().y() / 120)))
        self._emit(True)

    def mouseDoubleClickEvent(self, event):
        self._view = json.loads(json.dumps(simjob.DEFAULT_VIEW))
        self._on_view(None, True)


# ============================================================
#  Arm — 함수 호출 · 실물 미러링 · MuJoCo 프레임 표시
# ============================================================
class ArmPanelMixin:
    BACKGROUND_JOBS = simjob.BACKGROUND_JOBS
    PLAY_JOBS = simjob.PLAY_JOBS

    def _init_arm_state(self):
        self._jb_undo = deque(maxlen=3)   # Ctrl+Z: 블럭 배치의 이전 상태 최대 3 개
        self._jb_redo = deque(maxlen=3)   # Ctrl+Shift+Z: 되돌린 상태
        self._sim_frames = None
        self._sim_frame_path: Path | None = None
        self._sim_frame_mtime = None
        self._sim_timer = QTimer(self)
        self._sim_timer.setInterval(50)
        self._sim_timer.timeout.connect(self._poll_sim_frame)
        self._job_kind = None
        self._job_ok = False
        self._last_job = (None, False)
        self._pre_plan = None   # pack 스킬: 앞 단계 도는 동안 따로 푸는 XYZ IK {id, real, proc, out}
        self._rail_reset_job = False
        self._play_rail = "idle"
        self._play_wait = None
        self._seq = None            # Pack / Unpack 줄 실행 중이면 남은 블럭 id 목록
        self._seq_since = 0.0

    def _build_sim_panel(self) -> Card:
        card = Card("MuJoCo 시뮬레이션")
        self.sim_preview = SimView("시뮬레이션 준비 중…", self._on_sim_view)
        self.sim_preview.setToolTip("드래그: 회전 · 오른쪽 드래그: 이동 · 휠: 확대/축소 · 더블클릭: 기본 시점")
        card.add(self.sim_preview)
        self.sim_panel = card
        return card

    def _build_real_toggle(self) -> QHBoxLayout:
        """제어 탭 위 한 줄: 실물 연동 체크 + 모터 해제 + 팔 속도."""
        self.use_real_call = QCheckBox("실물 연동 (체크 해제 시 sim 만)")
        self.use_real_call.toggled.connect(self._on_real_toggle)
        self.arm_speed = line_edit("100.0", 64)
        self.arm_speed.setToolTip(f"0 < v ≤ {ARM_MAX_SPEED_DEG_S:g} · 실물은 관절 최대 속도, 시뮬은 follow 배율로 환산")
        return hbox(self.use_real_call, 12, button("reset", lambda _=False: self._call("reset")),
                    button("모터 해제", self._release_motors), 12,
                    label("팔 속도 (deg/s)", "muted"), self.arm_speed, None)

    def _build_arm_controls(self, page: QWidget):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        lay.addWidget(label("함수 호출 테스트", "cardTitle"))
        self._block_rows = {}
        for key, title in BLOCK_ROWS:
            row = BlockRow(key, self._jb_drop)
            self._block_rows[key] = row
            name = label(title, "muted"); name.setFixedWidth(52)
            if key == "idle":
                self._jb_add_btn = right = button("+ 추가", self._jb_add)
                right.setToolTip("joints/ 의 저장된 관절값 목록 · 체크 = 블럭 있음, 누르면 추가/삭제")
            else:
                right = button("▶  실행", lambda _=False, k=key: self._seq_start(k), "primary")
                right.setToolTip(f"{title} 줄의 블럭을 왼쪽부터 차례로 실행 (하나가 OK 로 끝나야 다음 · 실패/중지하면 멈춤)")
            right.setFixedWidth(84)
            lay.addLayout(hbox(name, row, right))
            lay.itemAt(lay.count() - 1).layout().setStretch(1, 1)
        lay.addWidget(label("블럭을 끌어 줄·순서를 바꾼다 · 클릭 = 선택 (Shift+클릭 = 범위) · 더블클릭 = 그것만 실행 · Delete = 선택 삭제 · 회색 = joints/ 관절값 (우클릭: 삭제)", "muted"))
        self._jb_refresh()
        cyc = hbox(*[button(t, lambda _=False, f=f: self._call(f), "primary")
                     for t, f in (("▶  적재 사이클", "pack_cycle"), ("▶  하차 사이클", "unload_cycle"), ("▶  데모", "demo"))],
                   16, button("■  중지", self._stop_call, "danger"), None)
        lay.addLayout(cyc)
        lay.addWidget(label("데모 = demo.py (moves_tmp.json 의 점을 reset → XYZ 반복) · 사이클 값은 manager/cycle.json", "muted"))
        lay.addWidget(label("레일", "cardTitle"))
        self._build_rail_rows(lay)
        lay.addStretch(1)

    def _suction(self, on: bool) -> bool:
        """흡착 ON/OFF (RealSuction grip()/un_grip() 과 같은 명령). 아두이노 미연결이면 False."""
        if not LINK.connected:
            self.put("err", "[흡착] 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return False
        return LINK.send("ON" if on else "OFF")

    # ---------- 블럭 줄 (Pack / Unpack / 대기, 배치는 joints/_buttons.json) ----------
    # 블럭 id: 기본 스킬 이름 (BUILTIN_BLOCKS) 또는 "j:<joints 이름>"
    def _jb_layout(self) -> dict[str, list[str]]:
        try:
            data = json.loads(JOINT_BUTTONS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if isinstance(data, list):   # 예전 형식: joints 이름 목록
            data = {"idle": [f"j:{n}" for n in data if isinstance(n, str)]}
        out = {key: [i for i in data.get(key, []) if isinstance(i, str) and (i in BUILTIN_BLOCKS or i.startswith("j:") or _xyz_block(i) or _pack_block(i) or _rail_block(i) is not None)]
               for key, _ in BLOCK_ROWS}   # 같은 블럭이 여러 번 있어도 된다 (복제)
        seen = {i for ids in out.values() for i in ids}
        out["idle"] = [*(b for b in BUILTIN_BLOCKS if b not in seen), *out["idle"]]   # 기본 스킬은 항상 어딘가에
        return out

    def _jb_save(self, layout, undo=True):
        if undo:
            old = self._jb_layout()
            if old != layout:
                self._jb_undo.append(old)
                self._jb_redo.clear()   # 새로 바꾸면 다시 실행할 것이 없어진다
        JOINTS_DIR.mkdir(exist_ok=True)
        JOINT_BUTTONS.write_text(json.dumps(layout, ensure_ascii=False) + "\n", encoding="utf-8")
        self._jb_refresh()

    def _jb_names(self) -> list[str]:
        return [i[2:] for ids in self._jb_layout().values() for i in ids if i.startswith("j:")]

    def _jb_block(self, block_id: str, row: str, index: int) -> BlockButton:
        """끌 때 넘기는 값은 자리 (row:index) — 같은 블럭이 여러 개여도 어느 것인지 안다."""
        joint, xyz, rail_mm = block_id.startswith("j:"), _xyz_block(block_id), _rail_block(block_id)
        if rail_mm is not None:
            b = BlockButton("mv_rail", f"{row}:{index}")
            b.setToolTip(f"레일만 {rail_mm:g} mm 로 MOVE (팔은 그대로) · 끌어서 이동 · 우클릭: 위치 확인/입력·복제·삭제")
            b.run = (lambda mm=rail_mm: self._rail_block_go(mm))
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda pos, b=b: self._jb_menu(b, row, index, "mv_rail", pos))
            return b
        pack = _pack_block(block_id)
        if pack:
            b = BlockButton(f"pack {pack[0]:g}, {pack[1]:g}, {pack[2]:g}", f"{row}:{index}")
            b.setToolTip("pack 스킬 = " + " → ".join(i.split(":", 1)[-1] for i in PACK_SKILL)
                         + " · 더블클릭하면 이 순서로 실행 · 우클릭: 좌표 입력/복제/삭제")
            b.run = (lambda i=block_id: self._seq_start("pack 스킬", [i]))
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda pos, b=b: self._jb_menu(b, row, index, b.text(), pos))
            return b
        if xyz:
            X, Y, Z, down = xyz
            text = f"XYZ {X:g}, {Y:g}, {Z:g}" + (" ↓" if down else "")
        else:
            text = block_id[2:] if joint else BUILTIN_BLOCKS[block_id]
        b = BlockButton(text, f"{row}:{index}")
        if xyz:
            b.setToolTip("XYZ 탭과 같은 이동 (적재 공간 mm" + (", 컵 아래로" if xyz[3] else "") + ") · 끌어서 이동 · 우클릭: 좌표 입력/복제/삭제")
            b.run = (lambda v=xyz: self._goto_xyz(xyz=v[:3], down=v[3], arm_first=True))
        elif joint:
            set_class(b, "joint")   # 회색 = joints/ 관절값
            b.setToolTip(f"joints/{text}.json 관절값으로 이동 (rail_mm 있으면 레일도 동시에) · 끌어서 이동 · 우클릭: 복제/삭제")
            b.run = (lambda n=text: self._call_joint(n))
        else:
            b.setToolTip(f"{block_id} · 끌어서 이동 · 우클릭: 복제/삭제")
            if block_id in SUCTION_BLOCKS:
                b.run = (lambda on=SUCTION_BLOCKS[block_id][0]: self._suction(on))
            else:
                b.run = (lambda f=block_id: self._call(f))
        b.setContextMenuPolicy(Qt.CustomContextMenu)
        b.customContextMenuRequested.connect(lambda pos, b=b: self._jb_menu(b, row, index, text, pos))
        return b

    def _jb_refresh(self):
        self._jb_sel, self._jb_anchor = set(), None   # 배치가 바뀌면 자리 (row, index) 가 달라지므로 선택을 푼다
        for key, ids in self._jb_layout().items():
            buttons = [self._jb_block(i, key, n) for n, i in enumerate(ids)]
            for n, b in enumerate(buttons):
                b.clicked.connect(lambda _=False, k=key, n=n: self._jb_click(k, n))
                b.doubleClicked.connect(b.run)
            self._block_rows[key].set_blocks(buttons)

    def _jb_click(self, row, index):
        """클릭 = 그 블럭 하나 선택 · Shift+클릭 = 마지막으로 클릭한 블럭부터 여기까지 전부 (줄은 Pack → Unpack → 대기 순으로 이어 본다).
        실행은 더블클릭."""
        order = [(key, n) for key, r in self._block_rows.items() for n in range(len(r.blocks()))]
        if QApplication.keyboardModifiers() & Qt.ShiftModifier and self._jb_anchor in order:
            a, b = sorted((order.index(self._jb_anchor), order.index((row, index))))
            self._jb_sel = set(order[a:b + 1])
        else:
            self._jb_sel, self._jb_anchor = {(row, index)}, (row, index)
        self._jb_paint()

    def _jb_paint(self):
        """선택된 블럭에 흰 테두리."""
        for key, r in self._block_rows.items():
            for n, b in enumerate(r.blocks()):
                b.setProperty("selected", (key, n) in self._jb_sel)
                b.style().unpolish(b); b.style().polish(b)

    def _jb_undo_last(self):
        """Ctrl+Z: 블럭 배치를 바로 전 상태로 (최대 3 번). joints/ 파일 (이름 변경 등) 은 되돌리지 않는다."""
        if not self._jb_undo:
            self.put("warn", "[블럭] 더 되돌릴 상태가 없습니다 (최대 3 번).\n"); return
        self._jb_redo.append(self._jb_layout())
        self._jb_save(self._jb_undo.pop(), undo=False)
        self.put("note", f"[블럭] 되돌림 · 남은 되돌리기 {len(self._jb_undo)} 번\n")

    def _jb_redo_last(self):
        """Ctrl+Shift+Z: 되돌린 것을 다시."""
        if not self._jb_redo:
            self.put("warn", "[블럭] 다시 실행할 것이 없습니다.\n"); return
        self._jb_undo.append(self._jb_layout())
        self._jb_save(self._jb_redo.pop(), undo=False)
        self.put("note", f"[블럭] 다시 실행 · 남은 다시 실행 {len(self._jb_redo)} 번\n")

    def _jb_cut(self):
        """Ctrl+X: 복사 + 삭제."""
        if getattr(self, "_jb_sel", None):
            self._jb_copy()
            self._jb_delete_selected()

    def _jb_clear_sel(self):
        if self._jb_sel:
            self._jb_sel, self._jb_anchor = set(), None
            self._jb_paint()

    def _jb_order(self, sel):
        """선택 자리들을 Pack → Unpack → 대기, 왼쪽 → 오른쪽 순으로."""
        rows = [key for key, _ in BLOCK_ROWS]
        return sorted(sel, key=lambda s: (rows.index(s[0]), s[1]))

    def _jb_copy(self):
        """Ctrl+C: 선택한 블럭들 (순서대로) 을 GUI 안에 기억."""
        if not getattr(self, "_jb_sel", None):
            return
        layout = self._jb_layout()
        self._jb_clip = [layout[r][i] for r, i in self._jb_order(self._jb_sel) if i < len(layout[r])]
        self.put("note", f"[블럭] {len(self._jb_clip)} 개 복사 · 넣을 곳에 마우스를 두고 Ctrl+V\n")

    def _jb_paste(self):
        """Ctrl+V: 마우스 커서가 있는 칸·자리에 끼워 넣는다. 커서가 블럭 칸 밖이면 선택한 마지막 블럭 뒤에."""
        clip = getattr(self, "_jb_clip", None)
        if not clip:
            self.put("warn", "[블럭] 복사한 블럭이 없습니다 · 블럭을 선택하고 Ctrl+C\n"); return
        from PySide6.QtGui import QCursor
        for key, r in self._block_rows.items():
            p = r.mapFromGlobal(QCursor.pos())
            if r.isVisible() and r.rect().contains(p):
                row, index = key, r.index_at(p.x(), p.y())
                break
        else:
            if not self._jb_sel:
                self.put("warn", "[블럭] 붙여 넣을 곳에 마우스를 두고 Ctrl+V 하세요.\n"); return
            row, last = self._jb_order(self._jb_sel)[-1]
            index = last + 1
        layout = self._jb_layout()
        layout[row][index:index] = clip
        self._jb_save(layout)
        self._jb_sel, self._jb_anchor = {(row, index + k) for k in range(len(clip))}, (row, index)   # 붙인 블럭들을 선택
        self._jb_paint()
        self.put("note", f"[블럭] {len(clip)} 개 붙여 넣음 ({dict(BLOCK_ROWS)[row]} {index + 1} 번째부터)\n")

    def _jb_delete_selected(self):
        """Delete 키: 선택한 블럭 삭제 (기본 스킬은 지워도 대기 줄에 다시 생긴다)."""
        if not getattr(self, "_jb_sel", None):
            return
        layout = self._jb_layout()
        for row, index in sorted(self._jb_sel, key=lambda s: -s[1]):   # 뒤에서부터 지워야 앞 자리가 안 밀린다
            if 0 <= index < len(layout[row]):
                layout[row].pop(index)
        self.put("note", f"[블럭] 선택한 {len(self._jb_sel)} 개 삭제.\n")
        self._jb_save(layout)

    def _jb_drop(self, row_key: str, source: str, index: int):
        layout = self._jb_layout()
        src_row, src_index = source.rsplit(":", 1)
        src_index = int(src_index)
        if src_row not in layout or not 0 <= src_index < len(layout[src_row]):
            return
        block_id = layout[src_row].pop(src_index)
        if src_row == row_key and src_index < index:
            index -= 1   # 같은 줄에서 오른쪽으로 옮기면 빠진 자리만큼 당겨진다
        layout[row_key].insert(index, block_id)
        self._jb_save(layout)

    def _jb_menu(self, b, row, index, text, pos):
        menu = QMenu(b)
        layout = self._jb_layout()
        rail_mm = _rail_block(layout[row][index]) if 0 <= index < len(layout[row]) else None
        if rail_mm is not None:
            menu.addAction(f"레일 {rail_mm:g} mm").setEnabled(False)   # 지금 값 확인
            menu.addAction("위치 입력").triggered.connect(lambda: self._jb_rail_edit(row, index))
            menu.addSeparator()
        menu.addAction("이 블럭 복제").triggered.connect(lambda: self._jb_edit(row, index, text, copy=True))
        if b.property("class") == "joint":
            menu.addAction("이름 변경").triggered.connect(lambda: self._jb_rename(text))
        if text.startswith(("XYZ ", "pack ")):
            menu.addAction("좌표 입력").triggered.connect(lambda: self._jb_xyz_edit(row, index))
        menu.addAction("이 블럭 삭제").triggered.connect(lambda: self._jb_edit(row, index, text, copy=False))
        menu.exec(b.mapToGlobal(pos))

    def _jb_rail_edit(self, row, index):
        layout = self._jb_layout()
        if not 0 <= index < len(layout[row]) or _rail_block(layout[row][index]) is None:
            return
        dlg = QDialog(self); dlg.setWindowTitle("mv_rail 위치 입력")   # XYZ 좌표 입력 창과 같은 모양
        edit = line_edit(f"{_rail_block(layout[row][index]):g}", 100)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept); buttons.rejected.connect(dlg.reject)
        v = QVBoxLayout(dlg)
        v.addWidget(label("레일 위치 mm (init 기준 0, -1000 ~ 1000) · 팔은 그대로", "muted", wrap=True))
        v.addLayout(hbox(label("레일", "muted"), edit, label("mm", "muted"), None))
        v.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        mm = _float(edit.text())
        if mm is None or not -1000 <= mm <= 1000:
            self.put("err", f"[mv_rail] 위치는 -1000 ~ 1000 mm 숫자: {edit.text()!r}\n"); return
        layout[row][index] = f"rail:{mm:g}"
        self._jb_save(layout)

    def _rail_block_go(self, mm: float) -> bool:
        """mv_rail 블럭: 레일만 MOVE (팔 그대로). 아두이노 미연결이면 False."""
        if not LINK.connected:
            self.put("err", "[mv_rail] 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return False
        self.put("note", f"[mv_rail] 레일 → {mm:g} mm\n")
        return LINK.send(f"MOVE {mm:.3f}")

    def _jb_xyz_edit(self, row, index):
        """XYZ 블럭 하나 (그 자리) 의 좌표 · 컵 아래로 를 바꾼다."""
        layout = self._jb_layout()
        if not 0 <= index < len(layout[row]):
            return
        pack = _pack_block(layout[row][index])
        if pack:
            X, Y, Z, down = (*pack, False)
        elif _xyz_block(layout[row][index]):
            X, Y, Z, down = _xyz_block(layout[row][index])
        else:
            return
        dlg = QDialog(self); dlg.setWindowTitle("pack 스킬 XYZ 좌표 입력" if pack else "XYZ 좌표 입력")
        edits = [line_edit(f"{v:g}", 80) for v in (X, Y, Z)]
        down_box = QCheckBox("컵 아래로 (보정용)"); down_box.setChecked(down)
        ok = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok.accepted.connect(dlg.accept); ok.rejected.connect(dlg.reject)
        v = QVBoxLayout(dlg)
        v.addWidget(label("적재 공간 기준 mm (XYZ 탭과 같음): X 입구 0 → 1220 · Y 옆벽 0 → 480 · Z 바닥 0", "muted", wrap=True))
        v.addLayout(hbox(*[w for n, e in zip("XYZ", edits) for w in (label(n, "muted"), e)], None))
        if not pack:   # pack 스킬은 컵이 +X 를 보는 삽입만
            v.addWidget(down_box)
        v.addWidget(ok)
        if dlg.exec() != QDialog.Accepted:
            return
        try:
            X, Y, Z = (float(e.text()) for e in edits)
        except ValueError:
            self.put("err", "[블럭] X, Y, Z 는 mm 숫자여야 합니다.\n"); return
        layout[row][index] = _pack_id(X, Y, Z) if pack else _xyz_id(X, Y, Z, down_box.isChecked())
        self._jb_save(layout)

    def _jb_rename(self, old: str):
        """회색 블럭 이름 변경 = joints/<old>.json → joints/<new>.json (안의 name 도) + 모든 줄의 같은 블럭(복제본 포함)."""
        if old in CODE_JOINTS:
            self.put("err", f"[블럭] {old} 은 코드(skills.py)가 이 이름으로 읽어서 바꿀 수 없습니다.\n"); return
        new, ok = QInputDialog.getText(self, "이름 변경", f"새 이름 (joints/{old}.json 파일 이름도 바뀜)", text=old)
        new = new.strip()
        if not ok or not new or new == old:
            return
        src, dst = JOINTS_DIR / f"{old}.json", JOINTS_DIR / f"{new}.json"
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
            if dst.exists():
                raise ValueError(f"joints/{new}.json 이 이미 있습니다")
            save_joint(new, data["q_deg"], data.get("rail_mm"))   # 이름 검사 + 새 파일 (name 갱신)
            src.unlink()
        except (OSError, ValueError, KeyError) as error:
            self.put("err", f"[블럭] 이름 변경 실패 · {error}\n"); return
        layout = self._jb_layout()
        for key in layout:
            layout[key] = [f"j:{new}" if i == f"j:{old}" else i for i in layout[key]]
        self._jb_save(layout)
        self.put("done", f"[블럭] {old} → {new} (joints/{new}.json)\n")

    def _jb_edit(self, row, index, text, copy: bool):
        layout = self._jb_layout()
        if not 0 <= index < len(layout[row]):
            return
        if copy:
            layout[row].insert(index + 1, layout[row][index])
        else:
            block_id = layout[row].pop(index)
            if block_id.startswith("j:") and not any(block_id in ids for ids in layout.values()):
                self.put("note", f"[블럭] '{text}' 삭제 (joints/{text}.json 파일은 그대로).\n")
        self._jb_save(layout)

    def _jb_add(self):
        """joints/*.json 전체를 + 추가 아래 목록으로. 체크 = 이미 블럭 있음 · 누르면 추가 (대기 줄) / 삭제."""
        have = self._jb_names()
        names = sorted(p.stem for p in JOINTS_DIR.glob("*.json") if not p.stem.startswith("_"))
        menu = QMenu(self._jb_add_btn)
        menu.addAction("XYZ 블럭 (좌표는 우클릭 → 좌표 입력)").triggered.connect(self._jb_add_xyz)
        menu.addAction("mv_rail 블럭 (위치는 우클릭 → 위치 입력)").triggered.connect(self._jb_add_rail)
        menu.addAction("pack 스킬 블럭 (좌표는 우클릭 → 좌표 입력)").triggered.connect(self._jb_add_pack)
        menu.addSeparator()
        for name in names:
            act = menu.addAction(name)
            act.setCheckable(True)
            act.setChecked(name in have)
            act.triggered.connect(lambda checked, n=name: self._jb_toggle(n, checked))
        btn = self._jb_add_btn
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _jb_add_rail(self):
        """대기 줄에 mv_rail 블럭 하나 — 처음 위치는 레일 MOVE 입력값 (숫자가 아니면 0)."""
        mm = _float(self.move_mm.text())
        layout = self._jb_layout()
        layout["idle"].append(f"rail:{mm if mm is not None and -1000 <= mm <= 1000 else 0:g}")
        self._jb_save(layout)

    def _jb_add_xyz(self):
        """대기 줄에 XYZ 블럭 하나 — 처음 좌표는 XYZ 탭 입력값."""
        try:
            X, Y, Z = (float(self.xyz_edits[k].text()) for k in "XYZ")
        except ValueError:
            X, Y, Z = 1054.0, 90.0, 68.0
        layout = self._jb_layout()
        layout["idle"].append(_xyz_id(X, Y, Z, self.xyz_down.isChecked()))
        self._jb_save(layout)

    def _jb_add_pack(self):
        """대기 줄에 pack 스킬 블럭 하나 — 처음 좌표는 XYZ 탭 입력값."""
        try:
            X, Y, Z = (float(self.xyz_edits[k].text()) for k in "XYZ")
        except ValueError:
            X, Y, Z = 1120.0, 90.0, 40.0
        layout = self._jb_layout()
        layout["idle"].append(_pack_id(X, Y, Z))
        self._jb_save(layout)

    def _jb_toggle(self, name: str, on: bool):
        layout, block_id = self._jb_layout(), f"j:{name}"
        present = any(block_id in ids for ids in layout.values())
        if on and not present:
            layout["idle"].append(block_id)
        elif not on and present:
            for key in layout:
                layout[key] = [i for i in layout[key] if i != block_id]   # 복제본까지 전부
            self.put("note", f"[블럭] '{name}' 삭제 (joints/{name}.json 파일은 그대로).\n")
        else:
            return
        self._jb_save(layout)

    # ---------- 줄 실행 (시퀀스) ----------
    def _seq_start(self, key: str, ids=None):
        """key 줄의 블럭들을 차례로. ids 를 주면 그 목록 (pack 스킬 블럭 하나만 누를 때)."""
        if self._busy():
            self.put("warn", "함수 호출 테스트가 실행 중입니다.\n"); return
        ids = self._jb_layout()[key] if ids is None else ids
        if not ids:
            self.put("warn", f"[{key}] 줄에 블럭이 없습니다 · 대기 줄에서 끌어 오세요.\n"); return
        self._seq, self._seq_key = list(ids), key
        self.put("note", f"[{key}] 시작 · " + " → ".join(i.split(":", 1)[1] if ":" in i else i for i in ids) + "\n")
        self._seq_next()

    def _seq_next(self):
        if self._seq is None:
            return
        if not self._seq:
            self.put("done", f"[{self._seq_key}] 완료.\n"); self._seq = None; return
        block_id = self._seq.pop(0)
        if _pack_block(block_id):   # pack 스킬 = 블럭 여러 개를 그 자리에 펼친다
            self._seq[0:0] = _pack_expand(block_id)
            self.put("note", f"[{self._seq_key}] pack 스킬 {block_id[5:]} 시작 · XYZ IK 는 앞 단계 동안 따로 푼다\n")
            self._pre_solve(_pack_expand(block_id)[PACK_SKILL.index("{xyz}")])
            self._seq_next(); return
        if block_id in SUCTION_BLOCKS:   # 작업(subprocess) 없이 바로 — 진공이 잡히거나 풀릴 시간만 기다린다
            on, settle_ms = SUCTION_BLOCKS[block_id]
            if not self._suction(on):
                self.put("err", f"[{self._seq_key}] {block_id} 실패로 멈춤.\n"); self._seq = None; return
            QTimer.singleShot(settle_ms, self._seq_next); return
        if _rail_block(block_id) is not None:   # 작업 없이 MOVE → 레일 도착까지 기다렸다가 다음
            if not self._rail_block_go(_rail_block(block_id)):
                self.put("err", f"[{self._seq_key}] mv_rail 실패로 멈춤.\n"); self._seq = None; return
            self._seq_since = time.monotonic()
            QTimer.singleShot(300, lambda: self._seq_wait_rail(force=True)); return
        if _xyz_block(block_id):
            X, Y, Z, down = _xyz_block(block_id)
            plan = self._take_pre_plan(block_id)
            if plan == "wait":   # 아직 푸는 중 → 조금 뒤 같은 블럭
                self._seq.insert(0, block_id); QTimer.singleShot(100, self._seq_next); return
            self._goto_xyz(xyz=(X, Y, Z), down=down, arm_first=True, plan=plan)
        elif block_id.startswith("j:"):
            self._call_joint(block_id[2:])
        else:
            self._call(block_id)
        if not self._busy():   # 시작 못 함 (검사 실패 등 — 이유는 위 로그)
            self.put("err", f"[{self._seq_key}] {block_id} 을 시작하지 못해 멈춤.\n"); self._seq = None

    def _pre_solve(self, xyz_id: str):
        """XYZ 블럭의 IK (planner.plan) 를 별도 프로세스로 미리 푼다 — 결과는 _take_pre_plan 이 가져간다."""
        X, Y, Z, _ = _xyz_block(xyz_id)
        real = self.use_real_call.isChecked()
        out = Path(tempfile.mkstemp(prefix="pack-plan-", suffix=".json")[1])
        try:
            proc = subprocess.Popen([*python_argv(need_viewer=False), "-c", PRE_PLAN_SCRIPT, str(XYZ_DIR), str(out),
                                     "real" if real else "sim", *map(str, xyz_to_world((X, Y, Z)))],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            self.put("warn", f"[pack] IK 미리 풀기 시작 실패 ({e}) · XYZ 단계에서 푼다.\n"); return
        self._pre_plan = dict(id=xyz_id, real=real, proc=proc, out=out, t0=time.monotonic())

    def _take_pre_plan(self, xyz_id: str):
        """→ "wait" (푸는 중), 미리 푼 {s, rows, calib}, 또는 None (없음·실패 → XYZ 단계에서 평소처럼 푼다)."""
        pre = self._pre_plan
        if pre is None or pre["id"] != xyz_id or pre["real"] != self.use_real_call.isChecked():
            return None
        if pre["proc"].poll() is None and time.monotonic() - pre["t0"] < 60:
            return "wait"
        self._pre_plan = None
        pre["proc"].kill()
        try:
            data = json.loads(pre["out"].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        pre["out"].unlink(missing_ok=True)
        if not data or data.get("plan") is None:
            self.put("warn", "[pack] 미리 푼 IK 없음 · XYZ 단계에서 다시 푼다.\n"); return None
        s_mm, rows = data["plan"]
        self.put("note", f"[pack] 미리 푼 IK 사용 · 레일 {s_mm:.0f} mm, 삽입 {len(rows)} 행 ({data['sec']:.1f} s 걸림)\n")
        return dict(s=s_mm, rows=rows, calib=data["calib"])

    def _seq_job_ended(self):
        """블럭 하나의 출력까지 다 읽음 (on_done) → OK 면 레일이 멈출 때까지 기다렸다가 다음, 아니면 줄 실행 멈춤."""
        if self._seq is None or self.runner.is_running():   # 아두이노 연결 등 작업 밖의 done 줄
            return
        if not self._job_ok:
            self.put("err", f"[{self._seq_key}] {self._job_kind} 가 OK 로 끝나지 않아 멈춤.\n"); self._seq = None; return
        self._seq_since = time.monotonic()
        QTimer.singleShot(200, self._seq_wait_rail)

    def _seq_wait_rail(self, force: bool = False):
        """force = mv_rail 블럭 (실물 연동 체크와 상관없이 레일은 실제로 움직인다)."""
        if self._seq is None:
            return
        rail_moving = (force or self.use_real_call.isChecked()) and LINK.connected and _load_rail() is None
        if rail_moving and time.monotonic() - self._seq_since < 60:
            QTimer.singleShot(200, lambda: self._seq_wait_rail(force)); return
        if rail_moving:
            self.put("warn", f"[{self._seq_key}] 레일 도착 신호가 60 s 동안 없음 · 그대로 다음 블럭.\n")
        self._seq_next()

    def _call_joint(self, name: str):
        """joints/<name>.json 관절값으로 팔 이동. json 에 "rail_mm" 가 있으면 레일도 동시에 그 위치로 (없으면 레일 유지).
        실물은 도착 확인까지, 레일은 팔 출발 때 GUI 가 MOVE 를 보낸다 (reset 과 같은 방식)."""
        try:
            rail_mm = json.loads((JOINTS_DIR / f"{name}.json").read_text(encoding="utf-8")).get("rail_mm")
        except (OSError, ValueError) as e:
            self.put("err", f"[버튼] joints/{name}.json 을 읽지 못함 ({e}) · 우클릭으로 버튼을 삭제하세요.\n"); return
        if rail_mm is not None and not (isinstance(rail_mm, (int, float)) and -1000 <= rail_mm <= 1000):
            self.put("err", f"[버튼] joints/{name}.json 의 rail_mm 은 -1000 ~ 1000 숫자: {rail_mm!r}\n"); return
        if self._busy():
            self.put("warn", "함수 호출 테스트가 실행 중입니다.\n"); return
        speeds = self._speed_values()
        if speeds is None:
            return
        speed_deg_s, follow_speed = speeds
        use_real = self.use_real_call.isChecked()
        can = self.devices.can_interface
        if use_real and self.devices.can_link.mode_pending:
            self.put("warn", f"CAN/MOVE_J 전환 결과를 확인한 뒤 {name} 로 이동하세요.\n"); return
        if use_real and rail_mm is not None and not LINK.connected:
            self.put("err", f"{name} 은 레일 {rail_mm:g} mm 도 함께 움직입니다 · 아두이노를 먼저 연결하세요.\n"); return
        self._rail_reset_job = use_real and rail_mm is not None
        self._stop_mirror()
        q = f"skills.load_joint({name!r})"
        if use_real:
            robot_init = ("from arm import real_arm_session\n"
                          f"    rail_request = [{rail_mm!r}]\n"
                          "    def show_joints(q_deg):\n"
                          "        if rail_request[0] is not None:\n"
                          f"            print({simjob.RAIL_WITH_ARM_MARKER!r} + f' {{rail_request[0]:.3f}}', flush=True)\n"
                          "            rail_request[0] = None\n"
                          "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                          "        on_step()")
            call = (f"with real_arm_session({can!r}, {speed_deg_s!r}) as arm: "
                    f"skills._move_real(arm, {q}, show_joints, {speed_deg_s!r}, name={name!r})")
        else:
            rail = "st.rail" if rail_mm is None else f"{rail_mm / 1000.0!r}"
            robot_init = "robot = Robot.sim(s.m, s.d, on_step=on_step)"
            call = (f"st = robot.state(); robot.follow([np.r_[st.rail, st.q], np.r_[{rail}, np.radians({q})]], "
                    f"speed={follow_speed!r})")
        self._start_sim_job("goto_joint", robot_init, call, mirror=use_real)

    # ---------- 제어 ----------
    def _speed_values(self):
        """(speed_deg_s, follow_speed) 또는 None (범위 밖)."""
        speed = _float(self.arm_speed.text())
        if speed is None or not (0 < speed <= ARM_MAX_SPEED_DEG_S):
            self.put("err", f"팔 속도는 0 초과 {ARM_MAX_SPEED_DEG_S:g} deg/s 이하 숫자여야 합니다: {self.arm_speed.text()!r}\n")
            return None
        # Robot.follow 는 speed=1 일 때 0.02 s 마다 최대 0.03 rad (≈86 deg/s) 진행
        return speed, speed / math.degrees(0.03 / 0.02)

    def _busy(self) -> bool:
        return self.runner.is_running() and self._job_kind not in self.BACKGROUND_JOBS

    def _stop_call(self):
        if self._seq is not None:   # 블럭 사이 (레일 대기) 에 눌러도 멈춘다
            self.put("warn", f"[{self._seq_key}] 줄 실행 중지.\n"); self._seq = None
        if LINK.connected and not ((self._rail_reset_job or self._job_kind in self.PLAY_JOBS) and self._busy()):
            LINK.send("STOP")   # 레일 STOP 버튼이 없어졌으므로 중지는 레일도 항상 멈춘다 (흡착은 그대로)
        if not self._busy():
            self.put("warn", "중지할 동작이 없습니다." + (" (실물 미러링만 실행 중)" if self.runner.is_running() else "") + "\n")
            return
        if (self._rail_reset_job or self._job_kind in self.PLAY_JOBS) and LINK.connected:
            LINK.send("STOP")
        self.runner.stop()

    def _on_sim_view(self, view, done):
        """마우스로 고친 시점 → view.json. 돌고 있는 시뮬 스크립트가 다음 프레임에 읽는다."""
        if self._sim_frames is None:
            self._sim_frames = tempfile.TemporaryDirectory(prefix="manibox-arm-")
        path = Path(self._sim_frames.name) / simjob.VIEW_FILE
        if view is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(json.dumps(view))
        if done and not self.runner.is_running() and self._job_kind in (None, "preview"):
            self._show_sim_pose()   # 멈춰 있는 기본 자세 화면이면 새 시점으로 다시 그린다

    def _show_sim_pose(self):
        self._start_sim_job("preview", robot_init="pass", call="pass", mirror=False)

    def _stop_mirror(self):
        if self.runner.is_running() and self._job_kind in self.BACKGROUND_JOBS:
            self.runner.stop(quiet=True)

    def _on_real_toggle(self, checked: bool):
        if checked:
            if not self.runner.is_running():
                self._start_mirror()
        else:
            self._stop_mirror()

    def _start_mirror(self):
        self._start_sim_job("mirror", robot_init="pass", call="while True: on_step(); time.sleep(.05)", mirror=True)

    def _release_wrist_preview(self):
        if self.devices.camera_connected("wrist"):
            self.devices.stop_camera("wrist", join=2.0)
            self.put("note", "GUI wrist 카메라 연결을 해제하고 실행합니다.\n")

    def _release_motors(self):
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 모터를 해제하세요.\n")
            return
        answer = QMessageBox.warning(
            self, "모터 해제",
            "PiPER 를 휴식 자세로 옮긴 뒤 6축 모터의 힘을 풉니다.\n"
            "이동 경로에 사람·물체가 없는지 확인하세요.\n"
            "(이동 중 오류가 나면 힘을 풀지 않고 그 자리에서 멈춥니다.)\n\n진행할까요?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            self._call("power_off", force_real=True)

    def _call(self, func: str, force_real: bool = False):
        if self._busy():
            self.put("warn", "함수 호출 테스트가 실행 중입니다.\n")
            return
        use_real = force_real or self.use_real_call.isChecked()
        speeds = self._speed_values()
        if speeds is None:
            return
        speed_deg_s, follow_speed = speeds
        can = self.devices.can_interface
        link = self.devices.can_link
        if use_real and func in simjob.REAL_SKILLS and link.mode_pending:
            self.put("warn", f"CAN/MOVE_J 전환 결과를 확인한 뒤 {func}를 실행하세요.\n")
            return
        if use_real and func in (*simjob.RAIL_WITH_ARM, *self.PLAY_JOBS) and not LINK.connected:
            self.put("err", f"실물 {func} 은 레일·흡착도 함께 움직입니다 · 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n")
            return
        if use_real and func in self.PLAY_JOBS and link.mode_pending:
            self.put("warn", f"CAN/MOVE_J 전환 결과를 확인한 뒤 {func} 를 실행하세요.\n")
            return
        self._rail_reset_job = use_real and func in simjob.RAIL_WITH_ARM
        self._stop_mirror()

        if use_real and func == "reset":   # 팔 mv_pos 가 끝난 뒤 레일 0 (도착까지 기다렸다가 OK)
            self._play_rail, self._play_wait = "idle", None
            robot_init = "from arm import real_arm_session\n    import play\n" + simjob.SHOW_JOINTS_RAIL
            call = (f"with real_arm_session({can!r}, {speed_deg_s!r}) as arm: "
                    f"skills.reset_real(arm, on_feedback=show_joints, speed_deg_s={speed_deg_s!r}); "
                    "play.request('RAIL_START 0.000'); play.request('RAIL_WAIT'); show_rail(0.0)")
            self._start_sim_job(func, robot_init, call, mirror=True, stdin=True)
            return

        if func in ("demo", "pack_cycle", "unload_cycle"):
            self._play_rail, self._play_wait = "idle", None
            module = "demo" if func == "demo" else "cycle"
            if use_real:
                if module == "cycle":   # 안의 align 이 손목 카메라를 직접 연다
                    self._release_wrist_preview()
                robot_init = f"import {module}\n" + simjob.SHOW_JOINTS_RAIL
                if func == "demo":
                    call = (f"demo.run_real({can!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r}, "
                            f"on_rail=show_rail, free=s.free)")
                else:
                    mode = func.split("_")[0]
                    call = (f"cycle.run_real({can!r}, {mode!r}, on_feedback=show_joints, "
                            f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail)")
            else:
                robot_init = f"import {module}\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
                if func == "demo":
                    call = f"demo.run_sim(robot, speed={follow_speed!r}, free=s.free)"
                else:
                    call = f"cycle.run_sim(robot, {func.split('_')[0]!r}, speed={follow_speed!r})"
            self._start_sim_job(func, robot_init, call, mirror=use_real, stdin=use_real)
            return

        if "alignment" in func:
            call = f'skills.alignment(robot, "{func.split("_")[1]}", speed={follow_speed!r})'
        else:
            call = f"skills.{func}(robot, speed={follow_speed!r}" + (", rail_mm=skills.MV_POS_RAIL_MM)" if func == "mv_pos" else ")")
        if use_real and func in simjob.REAL_SKILLS:
            robot_init = (
                "from arm import run_real_skill, power_off_arm\n"
                "    rail_request = [" + (simjob.RAIL_WITH_ARM[func] if self._rail_reset_job else "None") + "]\n"
                "    def show_joints(q_deg):\n"
                "        if rail_request[0] is not None:\n"
                f"            print({simjob.RAIL_WITH_ARM_MARKER!r} + f' {{rail_request[0]:.3f}}', flush=True)\n"
                "            rail_request[0] = None\n"
                "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                "        on_step()"
            )
            if func == "power_off":
                call = f"power_off_arm({can!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r})"
            else:
                if func == "align":
                    self._release_wrist_preview()
                call = f"run_real_skill({can!r}, {func!r}, on_feedback=show_joints, speed_deg_s={speed_deg_s!r})"
        elif use_real:
            release_link(self.log_q)
            robot_init = (f"robot = Robot.dual(s.m, s.d, arduino_port={arduino_port()!r}, "
                          f"can={can!r}, on_step=on_step)")
        else:
            robot_init = f"robot = Robot.sim(s.m, s.d, on_step=on_step, use_camera={'align' in func})"
        self._start_sim_job(func, robot_init, call, mirror=use_real)

    def _start_sim_job(self, kind, robot_init, call, mirror, stdin=False):
        self._sim_timer.stop()
        if self._sim_frames is None:
            self._sim_frames = tempfile.TemporaryDirectory(prefix="manibox-arm-")
        frame_path = Path(self._sim_frames.name) / "frame.ppm"
        script_path = Path(self._sim_frames.name) / f"{kind}.py"
        if kind not in self.BACKGROUND_JOBS:   # 배경 작업은 이전 화면을 두고 덮어쓴다 (시점 바꿀 때 깜빡임 없음)
            frame_path.unlink(missing_ok=True)
            self.sim_preview.set_text_only("시뮬레이션 준비 중…")
        script_path.write_text(simjob.build_sim_script(kind, robot_init, call, mirror, frame_path,
                                                       self.devices.can_interface))
        self._sim_frame_path = frame_path
        self._sim_frame_mtime = None
        self._job_kind = kind
        self._job_ok = False
        quiet = kind in self.BACKGROUND_JOBS
        if self.runner.start([*python_argv(need_viewer=False), str(script_path)], quiet=quiet, stdin=stdin):
            self._sim_timer.start()
        elif kind != "mirror":
            self.sim_preview.set_text_only("시뮬레이션 실행 실패 · 로그 확인")

    def _poll_sim_frame(self):
        frame_path = self._sim_frame_path
        running = self.runner.is_running()
        try:
            mtime = frame_path.stat().st_mtime_ns
        except FileNotFoundError:
            if not running:
                self.sim_preview.set_text_only("시뮬레이션 화면 생성 실패 · 로그 확인")
        else:
            if mtime != self._sim_frame_mtime and self.sim_preview.set_file(str(frame_path)):
                self._sim_frame_mtime = mtime
        if running:
            return
        self._sim_timer.stop()
        if self._job_kind not in self.BACKGROUND_JOBS:
            self._last_job = (self._job_kind, self._job_ok)
        if self._job_kind == "keyboard" and hasattr(self, "_keyboard_job_ended"):
            self._keyboard_job_ended()
        if self._job_kind == "get_joint" and hasattr(self, "_get_joint_ended"):
            self._get_joint_ended()
        if self._job_kind == "preview" and self.use_real_call.isChecked():
            self._start_mirror()   # 다른 작업은 출력을 끝까지 읽은 뒤 (_after_job) — 먼저 바꾸면 늦게 온 OK·종료가 mirror 몫이 된다

    def _after_job(self):
        """작업 출력을 끝까지 읽음 (on_done) → 실물 연동이면 미러링 재개."""
        if not self.runner.is_running() and self._job_kind not in self.BACKGROUND_JOBS and self.use_real_call.isChecked():
            self._start_mirror()

    # ---------- subprocess 출력 ----------
    def _arm_on_output(self, text: str):
        if text.strip() == "OK":   # 프로세스가 끝난 뒤에 읽히는 경우가 많다 — is_running 조건을 걸면 놓친다
            self._job_ok = True
            if self._last_job[0] == self._job_kind and not self.runner.is_running():
                self._last_job = (self._job_kind, True)   # 끝남 처리가 OK 줄보다 먼저 지나간 경우
        if self._rail_reset_job and text.startswith(simjob.RAIL_WITH_ARM_MARKER) and self.runner.is_running():
            LINK.send(f"MOVE {float(text.split()[-1]):.3f}")
        if self._job_kind in self.PLAY_JOBS and self.runner.is_running():
            self._play_on_line(text.strip())

    def _play_reply(self, ok: bool, reason: str = ""):
        self._play_wait = None
        self.runner.send_line("OK" if ok else f"FAIL {reason}")

    def _play_on_line(self, line: str):
        if line.startswith(simjob.PLAY_PREFIX):
            request = line[len(simjob.PLAY_PREFIX):].split()
            if request[0] == "RAIL_START":
                if LINK.send(f"MOVE {float(request[1]):.3f}"):
                    self._play_rail = "moving"
                    self._play_reply(True)
                else:
                    self._play_reply(False, "아두이노 연결 안 됨")
            elif request[0] == "RAIL_WAIT":
                if self._play_rail == "moving":
                    self._play_wait = "rail"
                elif self._play_rail in ("idle", "done"):
                    self._play_reply(True)
                else:
                    self._play_reply(False, self._play_rail)
            elif request[0] == "SUCTION":
                if LINK.send(request[1]):
                    self._play_wait = f"SUCTION {request[1]}"
                else:
                    self._play_reply(False, "아두이노 연결 안 됨")
            return
        if self._play_rail == "moving":
            if line == "DONE":
                self._play_rail = "done"
            elif line == "STOPPED" or line.startswith("ERROR"):
                self._play_rail = f"레일 {line}"
            if self._play_wait == "rail" and self._play_rail != "moving":
                self._play_reply(self._play_rail == "done", self._play_rail)
        elif self._play_wait and self._play_wait.startswith("SUCTION"):
            if line == self._play_wait:
                self._play_reply(True)
            elif line.startswith("ERROR"):
                self._play_reply(False, f"흡착 {line}")

    def _teardown_arm(self):
        self._sim_timer.stop()
        if self._sim_frames is not None:
            self._sim_frames.cleanup()
            self._sim_frames = None


# ============================================================
#  Camera — 카메라 선택 + 미리보기 2 개
# ============================================================
class CameraPanelMixin:
    UNUSED_CAMERA = "(사용 안 함)"

    def _build_camera_card(self) -> Card:
        card = Card("카메라  ·  wrist / overview")
        self._camera_combos: dict[str, QComboBox] = {}
        self._preview_views: dict[str, ImageView] = {}
        self._preview_titles: dict[str, object] = {}
        self._preview_shown: dict[str, object] = {}

        settings = QHBoxLayout(); settings.setSpacing(8)
        for role in CAMERA_ROLES:
            settings.addWidget(label(role, "muted"))
            combo = QComboBox()
            combo.setMinimumWidth(180)
            combo.currentIndexChanged.connect(lambda _i, r=role: self._camera_selected(r))
            self._camera_combos[role] = combo
            settings.addWidget(combo)
            settings.addSpacing(8)
        settings.addWidget(button("↻", self._refresh_camera_choices, width=36))
        self.aruco_check = QCheckBox("ArUco 인식")
        self.aruco_check.setChecked(self.devices.aruco_enabled)
        self.aruco_check.toggled.connect(lambda on: setattr(self.devices, "aruco_enabled", bool(on)))
        settings.addSpacing(8)
        settings.addWidget(self.aruco_check)
        settings.addStretch(1)
        card.add(settings)

        grid = QGridLayout(); grid.setSpacing(10)
        for column, role in enumerate(CAMERA_ROLES):
            title = label(role, "muted")
            view = ImageView("연결 안 됨 · 상단 바에서 클릭해 연결")
            grid.addWidget(title, 0, column)
            grid.addWidget(view, 1, column)
            grid.setColumnStretch(column, 1)
            self._preview_views[role] = view
            self._preview_titles[role] = title
        grid.setRowStretch(1, 1)
        card.add(grid)
        self._refresh_camera_choices()

        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(33)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self._preview_timer.start()
        return card

    def _refresh_camera_choices(self):
        cams = camdev.list_cameras()
        base = {self.UNUSED_CAMERA: ""}
        for cam in cams:
            base[f"{cam.label} · video{cam.index}"] = cam.key
        for role, combo in self._camera_combos.items():
            key = self.devices.camera_devices[role]
            dev = camdev.resolve(key, cams)
            if dev is not None and dev.key != key:
                key = dev.key
                self.devices.camera_devices[role] = key
            choices = dict(base)
            shown = next((text for text, k in choices.items() if k == key), None)
            if shown is None:
                shown = f"(연결 안 됨) {key.split('|')[0]}"
                choices[shown] = key
            combo.blockSignals(True)
            combo.clear()
            for text, k in choices.items():
                combo.addItem(text, k)
            combo.setCurrentText(shown)
            combo.blockSignals(False)

    def _camera_selected(self, role: str):
        combo = self._camera_combos[role]
        self.devices.camera_devices[role] = combo.currentData() or ""

    def _refresh_preview(self):
        dv = self.devices
        for role, view in self._preview_views.items():
            connected = dv.camera_connected(role)
            self._camera_combos[role].setEnabled(not connected)
            title = dv.camera_titles.get(role, role) if connected else role
            if self._preview_titles[role].text() != title:
                self._preview_titles[role].setText(title)
            if not connected:
                if self._preview_shown.get(role) != "off":
                    view.set_text_only("연결 안 됨 · 상단 바에서 클릭해 연결")
                    self._preview_shown[role] = "off"
                continue
            seq, item = dv.camera_latest.get(role, (0, None))
            if seq == self._preview_shown.get(role):
                continue
            self._preview_shown[role] = seq
            if item is None or isinstance(item, str):
                view.set_text_only(item or "")
            else:
                view.set_rgb(item)

    def _teardown_camera(self):
        self._preview_timer.stop()


# ============================================================
#  Rail
# ============================================================
class RailPanelMixin:
    def _build_rail_rows(self, lay):
        """Main 탭 아래: Initialize · Home · MOVE · SPEED · ACCEL."""
        self.move_mm = line_edit("100", 80, self._rail_move)
        self.speed_mm = line_edit("300", 80, self._rail_speed)
        self.accel_mm = line_edit("200", 80, self._rail_accel)
        lay.addLayout(hbox(button("Initialize", self._rail_init), button("Home", lambda: LINK.send("H")),
                           20, label("MOVE (mm, -1000~1000)", "muted"), self.move_mm, button("MOVE", self._rail_move, "primary"), None))
        lay.addLayout(hbox(label("SPEED (mm/s)", "muted"), self.speed_mm, button("SPEED 설정", self._rail_speed),
                           20, label("ACCEL (mm/s²)", "muted"), self.accel_mm, button("ACCEL 설정", self._rail_accel), None))

    def _rail_init(self):
        """INIT 은 레일을 움직이지 않지만 지금 자리를 0 으로 바꿔 저장된 위치를 덮어쓴다 — 항상 확인."""
        if QMessageBox.warning(self, "Initialize 확인", "영구 저장된 init 기준(레일 0 mm)을 지금 레일 위치로 바꿉니다.\n"
                               "레일은 움직이지 않지만, 이후 모든 레일 좌표(reset · mv_pos · XYZ · 사이클)가 이 자리 기준으로 바뀝니다.\n"
                               "기준을 일부러 새로 잡을 때만 누르세요.\n\n정말 init 기준을 바꿀까요?",
                               QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            LINK.send("INIT")
        else:
            self.put("warn", "[레일] Initialize 취소.\n")

    def _rail_move(self):
        mm = _float(self.move_mm.text())
        if mm is None or not (-1000.0 <= mm <= 1000.0):
            self.put("err", f"MOVE 값은 -1000 ~ 1000 mm: {self.move_mm.text()!r}\n"); return
        LINK.send(f"MOVE {mm:.3f}")

    def _rail_speed(self):
        v = _float(self.speed_mm.text())
        if v is None or not (math.isfinite(v) and v > 0):
            self.put("err", f"SPEED 값은 0 보다 큰 숫자 (mm/s): {self.speed_mm.text()!r}\n"); return
        LINK.send(f"SPEED {v:g}")

    def _rail_accel(self):
        v = _float(self.accel_mm.text())
        if v is None or not (math.isfinite(v) and v > 0):
            self.put("err", f"ACCEL 값은 0 보다 큰 숫자 (mm/s²): {self.accel_mm.text()!r}\n"); return
        LINK.send(f"ACCEL {v:g}")


# ============================================================
#  XYZ — 좌표 → 5제약 IK → 레일 + 팔
# ============================================================
# XYZ 탭의 입력·calibration 실측은 적재 공간 기준 (입구 끝 X 0 → 안쪽 1220, 옆벽 Y 0 → 480, 바닥판 윗면 Z 0) — 자로 잰 mm 그대로.
# 계획·데모·알고리즘은 모델 월드 좌표를 쓰므로 여기서 더해 넘긴다 (app.paths.XYZ_ORIGIN_WORLD_MM).


def _rail_block(block_id: str):
    """"rail:<mm>" → mm (float), 아니면 None."""
    if not block_id.startswith("rail:"):
        return None
    try:
        mm = float(block_id[5:])
    except ValueError:
        return None
    return mm if -1000 <= mm <= 1000 else None


def _xyz_id(X, Y, Z, down=False) -> str:
    return f"xyz:{X:g},{Y:g},{Z:g}" + (",down" if down else "")


def _xyz_block(block_id: str):
    """"xyz:X,Y,Z[,down]" → (X, Y, Z, down), 아니면 None."""
    if not block_id.startswith("xyz:"):
        return None
    parts = block_id[4:].split(",")
    try:
        if len(parts) == 3 or (len(parts) == 4 and parts[3] == "down"):
            return (*(float(v) for v in parts[:3]), len(parts) == 4)
    except ValueError:
        pass
    return None


PACK_SKILL = ("j:approach buffer", "suction_on", "rail:200", "j:tmp1", "{xyz}", "suction_off", "j:come back after packing")  # {xyz} = 블럭 좌표


XYZ_DIR = ROOT / "modules" / "arm" / "ik" / "xyz"
PRE_PLAN_SCRIPT = """
import json, sys, time
xyz_dir, out, mode, X, Y, Z = sys.argv[1], sys.argv[2], sys.argv[3], *map(float, sys.argv[4:7])
sys.path.insert(0, xyz_dir)
import planner
t0 = time.monotonic()
calib = planner.load_calib() if mode == "real" else planner.SIM_CALIB
p = planner.plan(X, Y, Z, calib, [])
json.dump({"plan": None if p is None else [p[0], p[1].tolist()], "calib": calib, "sec": time.monotonic() - t0}, open(out, "w"))
"""  # pack 스킬: GUI 를 막지 않게 별도 프로세스로 IK 를 미리 푼다 (_pre_solve)


def _pack_id(X, Y, Z) -> str:
    return f"pack:{X:g},{Y:g},{Z:g}"


def _pack_block(block_id: str):
    """"pack:X,Y,Z" → (X, Y, Z), 아니면 None."""
    xyz = _xyz_block("xyz:" + block_id[5:]) if block_id.startswith("pack:") else None
    return xyz[:3] if xyz and not xyz[3] else None


def _pack_expand(block_id: str) -> list[str]:
    X, Y, Z = _pack_block(block_id)
    return [_xyz_id(X, Y, Z) if i == "{xyz}" else i for i in PACK_SKILL]


def xyz_to_world(xyz):
    return tuple(float(v) + o for v, o in zip(xyz, XYZ_ORIGIN_WORLD_MM))


class XyzPanelMixin:
    def _build_xyz_controls(self, page: QWidget):
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        lay.addWidget(label("XYZ 모드 (접촉면 월드 좌표 → 레일 + 팔)", "cardTitle"))
        self.xyz_edits = {}
        row = []
        for name, default in (("X", "1054"), ("Y", "90"), ("Z", "68")):
            row += [label(f"{name} (mm)", "muted"), line_edit(default, 70, self._goto_xyz)]
            self.xyz_edits[name] = row[-1]
        self.xyz_down = QCheckBox("컵 아래로 (보정용)")
        self.xyz_down.setToolTip("흡착컵이 연직 아래를 보는 자세로 간다 (목표 40 mm 위 → 수직 하강). 도착 뒤 컵 끝 위치를 재서 calibration.")
        self.xyz_down.toggled.connect(self._xyz_down_toggled)
        lay.addLayout(hbox(*row, self.xyz_down, 12, button("▶  이동", self._goto_xyz, "primary"), button("■  중지", self._stop_call, "danger"),
                           button("reset", lambda: self._call("reset")),
                           button("calibration", self._calibrate_xyz), None))
        self._xyz_cmd = None   # 마지막 실물 XYZ 이동 명령 (X, Y, Z) — calibration 이 쓴다
        lay.addWidget(label(
            "입구 모서리 기준 mm (자로 잰 값 그대로, calibration 때 잰 옆벽 기준): X 입구 끝 0 → 안쪽 1220 · Y 옆벽 0 → 480 (월드 y 와 같은 방향) · "
            "Z 바닥판 윗면 0. 알고리즘 출력의 container_mm (안쪽 끝이 원점, 방향 반대) 과는 다른 기준. "
            "점 = 흡착컵 접촉면, 공구축은 +X (면 수직, roll 0) 고정 ('컵 아래로' 면 연직 아래). "
            "레일 위치는 IK 해에서 역산되고 점마다 다르다 (0 ~ 1000 mm 밖이면 해 없음). 실물/시뮬은 상단 '실물 연동' 체크. "
            "실물: 팔은 지금 자세에서 바로 출발 (레일이 먼저 움직이니 주변 확인), 레일 INIT · 아두이노 연결 필요. "
            "순서: 계획 → 시뮬 충돌 검사 → 레일 MOVE (DONE 대기) → pre-place (접촉면 −40 mm) → 5 mm 씩 삽입. "
            "돌아오기는 reset. 시뮬은 MuJoCo 모델값, 실물은 modules/arm/ik/xyz/calib.json 보정값을 쓴다.", "muted", wrap=True))
        lay.addStretch(1)

    def _xyz_down_toggled(self, checked: bool):
        if checked:   # 보정용 기본 점: 바닥에서 30 mm 띄운다 (보정 전이라 Z 0 이면 바닥을 누를 수 있다)
            for name, value in (("X", "412"), ("Y", "195"), ("Z", "10")):   # 처음 보정한 자리, 바닥에서 10 mm
                self.xyz_edits[name].setText(value)

    def _goto_xyz(self, *_, xyz=None, down=None, arm_first=False, plan=None):
        """xyz / down 을 주면 (XYZ 블럭) 그 값, 아니면 XYZ 탭 입력값. *_ 는 clicked / returnPressed 인자.
        arm_first (XYZ 블럭): 팔을 지금 레일에서 끝까지 움직인 뒤 레일을 옮긴다.
        plan = _take_pre_plan 결과 (pack 스킬) 면 IK 를 다시 풀지 않는다."""
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 XYZ 이동을 시작하세요.\n"); return
        try:
            X, Y, Z = xyz if xyz is not None else (float(self.xyz_edits[k].text()) for k in ("X", "Y", "Z"))
        except ValueError:
            self.put("err", "[xyz] X, Y, Z 는 mm 숫자여야 합니다.\n"); return
        speeds = self._speed_values()
        if speeds is None:
            return
        speed_deg_s, follow_speed = speeds
        use_real = self.use_real_call.isChecked()
        if use_real and not LINK.connected:
            self.put("err", "[xyz] 실물 이동은 레일도 움직입니다 · 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return
        if use_real and self.devices.can_link.mode_pending:
            self.put("warn", "CAN/MOVE_J 전환 결과를 확인한 뒤 XYZ 이동을 실행하세요.\n"); return
        rail_now = _load_rail() if use_real and arm_first else None
        if use_real and arm_first and rail_now is None:
            self.put("err", "[xyz] 팔 먼저 이동하려면 지금 레일 위치를 알아야 합니다 (이동 중이거나 모름) · 레일이 멈춘 뒤 다시 누르세요.\n"); return
        self._stop_mirror()
        self._rail_reset_job = False
        self._play_rail, self._play_wait = "idle", None
        can = self.devices.can_interface
        down = self.xyz_down.isChecked() if down is None else down
        box_xyz = (X, Y, Z)
        X, Y, Z = xyz_to_world(box_xyz)   # 계획은 모델 월드 좌표
        if use_real:
            robot_init = "import goto_xyz\n" + simjob.SHOW_JOINTS_RAIL
            call = (f"goto_xyz.run_real_gui({can!r}, {X!r}, {Y!r}, {Z!r}, on_feedback=show_joints, "
                    f"speed_deg_s={speed_deg_s!r}, on_rail=show_rail, free=s.free, down={down!r}, rail_now_mm={rail_now!r}"
                    + ("" if plan is None else f", plan=({plan['s']!r}, np.array({plan['rows']!r})), calib={plan['calib']!r}") + ")")
        else:
            robot_init = "import goto_xyz\n    robot = Robot.sim(s.m, s.d, on_step=on_step)"
            call = (f"goto_xyz.run_sim(robot, {X!r}, {Y!r}, {Z!r}, speed={follow_speed!r}, free=s.free, down={down!r}, arm_first={arm_first!r}"
                    + ("" if plan is None else f", plan=({plan['s']!r}, np.array({plan['rows']!r}))") + ")")
        self.put("note", f"[xyz] {'실물' if use_real else '시뮬'} 이동 → 적재 공간 X {box_xyz[0]:g} Y {box_xyz[1]:g} Z {box_xyz[2]:g} mm"
                         f"{' · 컵 아래로' if down else ''} (아래 로그의 '목표' 는 모델 월드 = +{XYZ_ORIGIN_WORLD_MM})\n")
        self._xyz_cmd = box_xyz if use_real else None
        self._start_sim_job("goto_xyz", robot_init, call, mirror=use_real, stdin=use_real)

    def _calibrate_xyz(self):
        """마지막 실물 XYZ 이동 지점의 실측 좌표로 calib.json 의 베이스 위치를 고친다 (planner.calibrate). 움직이지 않는다."""
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 calibration 하세요.\n"); return
        if self._xyz_cmd is None or self._last_job != ("goto_xyz", True):
            self.put("err", "[calibration] 마지막으로 끝난 동작이 성공한 실물 XYZ 이동이어야 합니다 (팔이 그 자리에 있어야 함).\n"); return
        X, Y, Z = self._xyz_cmd
        answer = QMessageBox.warning(
            self, "calibration",
            f"마지막으로 이동한 좌표 ({X:g}, {Y:g}, {Z:g}) 의 흡착컵 접촉면 중심을 적재 공간 기준 (입구 끝·옆벽·바닥판 = 0, mm) 으로 실측해 입력합니다.\n"
            "보정은 calib.json 의 베이스 위치를 바꿔 이후 모든 XYZ 이동에 적용됩니다.\n"
            "공중(상자 없는 자리) 에서 재야 정확합니다. 계속할까요?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        text, ok = QInputDialog.getText(self, "calibration", "실측 X' Y' Z' (mm, 공백 구분)", text=f"{X:g} {Y:g} {Z:g}")
        if not ok:
            return
        try:
            measured = [float(v) for v in text.split()]
            assert len(measured) == 3
        except (ValueError, AssertionError):
            self.put("err", "[calibration] 숫자 세 개 (X' Y' Z') 를 공백으로 구분해 입력하세요.\n"); return
        import sys
        xyz_dir = str(ROOT / "modules" / "arm" / "ik" / "xyz")
        if xyz_dir not in sys.path:
            sys.path.insert(0, xyz_dir)
        import planner
        r = planner.calibrate(xyz_to_world((X, Y, Z)), xyz_to_world(measured))   # 차이는 같고, 기록은 모델 월드로
        delta = ", ".join(f"{v:+.1f}" for v in r["delta_mm"])
        lines = "\n".join(f"{k}: {r['old'][k]:g} → {r['new'][k]:g}" for k in r["old"])
        self.put("done", f"[calibration] delta ({delta}) mm → calib.json 저장\n{lines}\n")
        QMessageBox.information(self, "calibration 완료", f"delta (mm): {delta}\n\n{lines}\n\n다음 XYZ 이동부터 적용됩니다.")


# ============================================================
#  Keyboard — 팔 · 레일 · 흡착 키 조작
# ============================================================
class KeyboardPanelMixin:
    KB_STEPS_DEG = (0.1, 0.5, 1.0, 2.0, 5.0)
    KB_HELP = ("1~6 관절 선택 · ←/→ 선택 관절 감소/증가 (움직이는 중 반대 키 = 정지) · [ / ] step 감소/증가 · "
               "0 모든 관절 0° · ↑/↓ 레일 +/− (Ctrl+↑/↓ 는 작은 step, 이동 중 반대 키 = 정지, INIT 불필요) · "
               "p 레일 목표 위치로 · o 레일 원점(0 mm)으로 · q 흡착 ON/OFF · Esc 긴급정지 (키보드 모드도 끝남) · "
               "Enter 현재 관절값(actual)을 modules/arm/storage.json 에 한 행 추가 · "
               "Shift 지금 wrist 카메라에 보이는 마커를 align 목표로 저장 (실물 모드) · "
               "Ctrl+Shift 컵을 마커에 댄 지금 자세를 align 접촉 자세로 저장")

    def _build_keyboard_controls(self, page: QWidget):
        self._kb_active = False
        self._kb_real = False
        self._kb_joint = 0
        self._kb_step = self.KB_STEPS_DEG.index(1.0)
        self._kb_rail_dir = 0
        self._kb_rail_since = 0.0
        self._kb_rail_mm = None
        self._kb_suction = None
        self._kb_actual = None

        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        self.kb_button = button("키보드 모드 시작", self._toggle_keyboard, "primary")
        self.kb_rail_step = line_edit("100", 60)
        self.kb_rail_fine = line_edit("50", 60)
        self.kb_rail_goto = line_edit("600", 60)
        lay.addLayout(hbox(self.kb_button, 12, label("레일 step (mm)", "muted"), self.kb_rail_step,
                           label("Ctrl+화살표", "muted"), self.kb_rail_fine, label("p 목표 (mm)", "muted"), self.kb_rail_goto,
                           label("팔 속도는 상단 '팔 속도' · 실물/시뮬은 '실물 연동'", "muted"), None))
        self.kb_pad = KeyPad()
        self.kb_pad.keyPressed.connect(self._on_kb_key)
        pad = QVBoxLayout(self.kb_pad)
        pad.setContentsMargins(12, 10, 12, 10)
        pad.setSpacing(4)
        self.kb_status = label("", "mono")
        self.kb_joints = label("goal   -\nactual -", "mono")
        pad.addWidget(self.kb_status)
        pad.addWidget(self.kb_joints)
        pad.addWidget(label(self.KB_HELP, "muted", wrap=True))
        lay.addWidget(self.kb_pad)
        lay.addStretch(1)
        self._kb_update_status()

    def _kb_update_status(self):
        suction = {None: "?", True: "ON", False: "OFF"}[self._kb_suction]
        rail = {0: "정지", 1: "+ 이동 중", -1: "− 이동 중"}[self._kb_rail_dir]
        rail += f" ({self._kb_rail_mm:.1f} mm)" if self._kb_rail_mm is not None else " (위치 ?)"
        self.kb_status.setText(
            f"{'● 켜짐' if self._kb_active else '○ 꺼짐'}   관절 J{self._kb_joint + 1}   "
            f"step {self.KB_STEPS_DEG[self._kb_step]:g}°   레일 {rail}   흡착 {suction}")

    def _toggle_keyboard(self):
        if self._kb_active:
            self._stop_keyboard()
        else:
            self._start_keyboard()

    def _start_keyboard(self):
        if hasattr(self, "_gj_active") and self._gj_active():   # Get Joint 켜져 있으면 끄고 바로 시작
            self.runner.stop(quiet=True)
            self._get_joint_ended()
            self.put("note", "[Get Joint] 종료 → 키보드 모드로 전환.\n")
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 키보드 모드를 시작하세요.\n"); return
        speeds = self._speed_values()
        if speeds is None:
            return
        speed = speeds[0]
        use_real = self.use_real_call.isChecked()
        if use_real and self.devices.can_link.mode_pending:
            self.put("warn", "CAN/MOVE_J 전환 결과를 확인한 뒤 키보드 모드를 시작하세요.\n"); return
        self._stop_mirror()
        can = self.devices.can_interface
        if use_real:
            robot_init = ("from arm import run_keyboard\n"
                          "    def show_joints(q_deg):\n"
                          "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                          "        on_step()")
            call = f"run_keyboard({can!r}, on_feedback=show_joints, speed_deg_s={speed!r})"
        else:
            robot_init = ("import teleop\n"
                          "    def sim_read():\n"
                          "        return np.degrees(s.d.qpos[1:7])\n"
                          "    def sim_command(q_deg):\n"
                          "        s.d.qpos[1:7] = np.radians(q_deg)\n"
                          "        on_step()\n"
                          "    def sim_rail_read():\n"
                          "        return s.d.qpos[0] * 1000.0\n"
                          "    def sim_rail_command(mm):\n"
                          "        s.d.qpos[0] = mm / 1000.0")
            call = f"teleop.run(sim_read, sim_command, None, {speed!r}, rail=(sim_rail_read, sim_rail_command))"
        self._start_sim_job("keyboard", robot_init, call, mirror=use_real, stdin=True)
        if not self.runner.is_running():
            return
        self._kb_active = True
        self._kb_real = use_real
        self._kb_actual = None
        if not use_real:
            self._kb_rail_mm, self._kb_rail_dir = None, 0   # 시뮬 레일 위치는 [KB] 상태 줄로 받는다
        self.kb_button.setText("키보드 모드 종료")
        self.kb_pad.setFocus()
        if LINK.connected:
            LINK.send("POS")
        self.put("note", f"[키보드] {'실물' if use_real else '시뮬'} 조작 시작 · 키 입력 영역(초록 테두리)을 클릭해 포커스를 두세요.\n")
        self._kb_update_status()

    def _stop_keyboard(self):
        if self._kb_active:
            self._kb_active = False
            if self._kb_rail_dir and LINK.connected:
                LINK.send("STOP")
            self._kb_rail_dir = 0
            if self.runner.is_running() and self._job_kind == "keyboard":
                self.runner.send_line("QUIT")
                for _ in range(20):
                    if not self.runner.is_running():
                        break
                    time.sleep(.05)
                if self.runner.is_running():
                    self.runner.stop()
        self.kb_button.setText("키보드 모드 시작")
        self._kb_update_status()

    def _keyboard_job_ended(self):
        if self._kb_active:
            self.put("warn", "[키보드] 팔 조작 프로세스가 끝나 키보드 모드를 종료합니다.\n")
            self._stop_keyboard()

    def _on_kb_key(self, event):
        if not self._kb_active:
            return
        key = event.key()
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        joint = self._kb_joint
        step = self.KB_STEPS_DEG[self._kb_step]
        if Qt.Key_1 <= key <= Qt.Key_6:
            self._kb_joint = key - Qt.Key_1
        elif key in (Qt.Key_Left, Qt.Key_Right):
            self.runner.send_line(f"STEP {joint + 1} {step if key == Qt.Key_Right else -step:g}")
        elif key == Qt.Key_BracketLeft:
            self._kb_step = max(0, self._kb_step - 1)
        elif key == Qt.Key_BracketRight:
            self._kb_step = min(len(self.KB_STEPS_DEG) - 1, self._kb_step + 1)
        elif key == Qt.Key_0:
            self.runner.send_line("ZERO")
        elif key in (Qt.Key_Up, Qt.Key_Down):
            self._kb_rail(+1 if key == Qt.Key_Up else -1, ctrl)
        elif key == Qt.Key_Q:
            self._kb_toggle_suction()
        elif key == Qt.Key_P:
            self._kb_rail_goto()
        elif key == Qt.Key_O:
            self._kb_rail_goto(0.0)
        elif key in (Qt.Key_Return, Qt.Key_Enter):
            self._kb_save_pose()
        elif key == Qt.Key_Shift:
            if ctrl:
                self._kb_save_contact_pose()
            else:
                self._kb_save_target_marker()
        elif key == Qt.Key_Escape:
            self.runner.send_line("HOLD")
            if LINK.connected and self._kb_rail_dir:
                LINK.send("STOP")
        else:
            return
        self._kb_update_status()

    def _kb_save_pose(self):
        if self._kb_actual is None:
            self.put("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"); return
        path = KB_STORAGE
        try:
            rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            if not isinstance(rows, list):
                raise ValueError("최상위가 배열이 아님")
            rows.append(list(self._kb_actual))
            path.write_text("[\n" + ",\n".join(" " + json.dumps(row) for row in rows) + "\n]\n", encoding="utf-8")
        except (OSError, ValueError) as error:
            self.put("err", f"[키보드] {path.name} 저장 실패 · {error}\n"); return
        text = " ".join(f"{v:7.1f}" for v in self._kb_actual)
        self.put("done", f"[키보드] 저장 #{len(rows)} → {path.name}: {text}\n")

    def _kb_save_target_marker(self):
        if not self._kb_real:
            self.put("warn", "[키보드] 목표 마커 저장은 실물 모드에서만 됩니다.\n"); return
        if self._kb_actual is None:
            self.put("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"); return
        found, w, h, seen = self.devices.camera_markers.get("wrist", ({}, 0, 0, 0.0))
        if not found or time.monotonic() - seen > 0.5:
            self.put("warn", "[키보드] wrist 카메라에 마커가 안 보여 저장하지 않았습니다 "
                             "(wrist 연결 · ArUco 표시 켜기 · 마커가 화면에 있는지 확인).\n"); return
        marker_id, corners = max(found.items(), key=lambda kv: math.dist(kv[1][0], kv[1][2]))
        path = KB_TARGET_MARKER
        try:
            path.write_text(json.dumps({"id": marker_id, "corners_px": corners.round(2).tolist(),
                                        "image_size": [w, h], "q_deg": list(self._kb_actual)}, indent=1) + "\n",
                            encoding="utf-8")
        except OSError as error:
            self.put("err", f"[키보드] {path.name} 저장 실패 · {error}\n"); return
        self.put("done", f"[키보드] 목표 마커 저장 → {path.name}: ID{marker_id} · {w}x{h} · "
                         f"대각선 {math.dist(corners[0], corners[2]):.0f}px · 접촉 자세는 다시 저장해야 합니다 "
                         "(상자를 그대로 두고 컵을 마커에 댄 뒤 Ctrl+Shift)\n")

    def _kb_save_contact_pose(self):
        if not self._kb_real:
            self.put("warn", "[키보드] 접촉 자세 저장은 실물 모드에서만 됩니다.\n"); return
        if self._kb_actual is None:
            self.put("warn", "[키보드] 아직 관절값을 받지 못했습니다 · 잠시 뒤 다시 누르세요.\n"); return
        path = KB_TARGET_MARKER
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["contact_q_deg"] = list(self._kb_actual)
            path.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
        except (OSError, ValueError) as error:
            self.put("err", f"[키보드] 접촉 자세 저장 실패 — 먼저 Shift 로 목표 마커를 저장하세요 · {error}\n"); return
        text = " ".join(f"{v:7.1f}" for v in self._kb_actual)
        self.put("done", f"[키보드] 접촉 자세 저장 → {path.name}: {text}\n")

    def _kb_rail(self, direction, fine=False):
        if not self._kb_real:   # 실물 연동 꺼짐 → 시뮬 레일만 (아두이노에 보내지 않음)
            step = _float((self.kb_rail_fine if fine else self.kb_rail_step).text())
            if step is None or not 0 < step <= 1000:
                self.put("err", "[키보드] 레일 step 은 0 초과 1000 mm 이하 숫자.\n"); return
            self.runner.send_line(f"RAILSTEP {direction * step:g}"); return
        if not LINK.connected:
            self.put("warn", "[키보드] 레일: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return
        if self._kb_rail_dir and time.monotonic() - self._kb_rail_since > 15:
            self._kb_rail_dir = 0
        if self._kb_rail_dir == -direction:
            LINK.send("STOP"); return
        if self._kb_rail_dir == direction:
            return
        step = _float((self.kb_rail_fine if fine else self.kb_rail_step).text())
        limit = 1000.0 if self._kb_rail_mm is not None else 200.0
        if step is None or not (0 < step <= limit):
            self.put("err", f"[키보드] 레일 step 은 0 초과 {limit:g} mm 이하 숫자"
                            + ("" if limit == 1000.0 else " (INIT 전 JOG 한계)") + ".\n"); return
        if self._kb_rail_mm is not None:
            target = min(1000.0, max(-1000.0, self._kb_rail_mm + direction * step))
            if abs(target - self._kb_rail_mm) < 1e-3:
                self.put("warn", f"[키보드] 레일 끝입니다 ({target:g} mm).\n"); return
            command = f"MOVE {target:.3f}"
        else:
            command = f"JOG {direction * step:+g}"
            self.put("warn", "[키보드] 레일 위치를 모름 (INIT 전?) → JOG 상대 이동 시도. INIT 했다면 위치는 연결 때 자동 복원됩니다.\n")
        if LINK.send(command):
            self._kb_rail_dir = direction
            self._kb_rail_since = time.monotonic()

    def _kb_rail_goto(self, target=None):
        if not self._kb_real:   # 시뮬 레일만
            target = _float(self.kb_rail_goto.text()) if target is None else target
            if target is None or not 0 <= target <= 1000:
                self.put("err", "[키보드] 시뮬 레일 목표는 0 ~ 1000 mm 숫자.\n"); return
            self.kb_pad.setFocus()
            self.runner.send_line(f"RAIL {target:g}"); return
        if not LINK.connected:
            self.put("warn", "[키보드] 레일: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return
        if self._kb_rail_dir and time.monotonic() - self._kb_rail_since <= 15:
            LINK.send("STOP"); return
        if target is None:
            target = _float(self.kb_rail_goto.text())
        if target is None or not (-1000 <= target <= 1000):
            self.put("err", "[키보드] 레일 목표는 -1000 ~ 1000 mm 숫자.\n"); return
        if self._kb_rail_mm is None:
            self.put("warn", "[키보드] 레일 위치를 모름 — INIT(또는 실측 위치 적용) 후 사용하세요. \n"); return
        if abs(target - self._kb_rail_mm) < 1e-3:
            self.put("note", f"[키보드] 레일이 이미 {target:g} mm 입니다.\n"); return
        self.kb_pad.setFocus()
        if LINK.send(f"MOVE {target:.3f}"):
            self._kb_rail_dir = 1 if target > self._kb_rail_mm else -1
            self._kb_rail_since = time.monotonic()

    def _kb_toggle_suction(self):
        if not LINK.connected:
            self.put("warn", "[키보드] 흡착: 아두이노를 먼저 연결하세요 (상단 바의 Arduino 클릭).\n"); return
        LINK.send("OFF" if self._kb_suction else "ON")

    def _kb_on_output(self, text: str) -> bool:
        """[KB] 상태 줄은 가로채고(True), 아두이노 응답으로 레일·흡착 상태를 갱신한다."""
        line = text.strip()
        if line.startswith("[KB] "):
            try:
                fields = dict(part.split("=", 1) for part in line[5:].split())
                goal, actual = fields["goal"], fields["actual"]
                if "rail" in fields:   # 시뮬 레일
                    self._kb_rail_mm = float(fields["rail"])
                    self._kb_update_status()
                fmt = lambda values: " ".join(f"{float(v):7.1f}" for v in values.split(","))
                self._kb_actual = [float(v) for v in actual.split(",")]
                self.kb_joints.setText(f"goal   {fmt(goal)}\nactual {fmt(actual)}")
            except (ValueError, KeyError):
                pass
            return True
        if line in ("DONE", "STOPPED", "ALREADY STOPPED", "RETURNED TO HOME") or line.startswith("ERROR"):
            if not line.startswith("ERROR: Motor busy"):
                self._kb_rail_dir = 0
        if line.startswith("POSITION: ") and (self._kb_real or not self._kb_active):   # 시뮬 키보드 중엔 시뮬 레일 값 유지
            self._kb_rail_mm = _float(line[len("POSITION: "):].split()[0])
        elif line == "INITIALIZED":
            self._kb_rail_mm = 0.0
        elif line == "SUCTION ON":
            self._kb_suction = True
        elif line == "SUCTION OFF":
            self._kb_suction = False
        self._kb_update_status()
        return False

    def _teardown_keyboard(self):
        if self._kb_active:
            self._stop_keyboard()


# ============================================================
#  Get Joint — 실물 관절값을 별칭으로 joints/<별칭>.json 에 저장
# ============================================================
JOINTS_DIR = ROOT / "joints"
BLOCK_ROWS = (("pack", "Pack"), ("unpack", "Unpack"), ("idle", "대기"))
BUILTIN_BLOCKS = {"reset": "reset", "mv_pos": "mv_pos",   # reset 은 모터 해제 왼쪽 고정 버튼 + 끌어 쓰는 블럭 둘 다
                  "approach_to_buffer": "approach_to_buffer", "align": "align(구현 x)",
                  "suction_on": "suction ON", "suction_off": "suction OFF"}
SUCTION_BLOCKS = {"suction_on": (True, 1000), "suction_off": (False, 500)}   # (ON?, 줄 실행에서 다음 블럭까지 기다릴 ms)
JOINT_BUTTONS = JOINTS_DIR / "_buttons.json"
CODE_JOINTS = {"approach_to_buffer"}   # skills.load_joint 로 코드가 이름을 정해 읽는 파일 — 이름 변경 금지   # 함수 호출 테스트의 + 추가 버튼 목록 ('_' 로 시작하는 이름은 관절값이 아님)
GJ_PREFIX = "[GJ] "


def save_joint(name: str, q_deg, rail_mm: float | None = None) -> Path:
    """joints/<name>.json 에 {"name", "q_deg"[, "rail_mm"]} 저장. rail_mm=None (레일 위치 모름) 이면 키를 넣지 않는다. 이름에 경로 문자는 금지."""
    name = name.strip()
    if not name or name.startswith((".", "_")) or any(c in name for c in '/\\'):
        raise ValueError(f"쓸 수 없는 이름: {name!r}")
    JOINTS_DIR.mkdir(exist_ok=True)
    path = JOINTS_DIR / f"{name}.json"
    data = {"name": name, "q_deg": [round(float(v), 3) for v in q_deg]}
    if rail_mm is not None:
        data["rail_mm"] = round(float(rail_mm), 1)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return path


class GetJointPanelMixin:
    GJ_HELP = ("PiPER 관절 피드백만 읽습니다 (명령 없음 · 모터 해제 상태에서 손으로 옮겨도 됨). "
               "입력 영역을 클릭한 뒤 Enter → 지금 관절값을 잡고 별칭을 입력하면 joints/<별칭>.json 으로 저장.")

    def _build_get_joint_controls(self, page: QWidget):
        self._gj_q = None
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        self.gj_button = button("Get Joint 시작", self._toggle_get_joint, "primary")
        lay.addLayout(hbox(self.gj_button, label(f"저장 위치: {JOINTS_DIR}", "muted"), None))
        self.gj_pad = KeyPad()
        self.gj_pad.keyPressed.connect(self._on_gj_key)
        pad = QVBoxLayout(self.gj_pad)
        pad.setContentsMargins(12, 10, 12, 10)
        self.gj_joints = label("○ 꺼짐", "mono")
        pad.addWidget(self.gj_joints)
        pad.addWidget(label(self.GJ_HELP, "muted", wrap=True))
        lay.addWidget(self.gj_pad)
        lay.addStretch(1)

    def _gj_active(self) -> bool:
        return self._job_kind == "get_joint" and self.runner.is_running()

    def _toggle_get_joint(self):
        if self._gj_active():
            self.runner.stop(quiet=True)
            return
        if getattr(self, "_kb_active", False):   # 키보드 모드 켜져 있으면 끄고 바로 시작
            self._stop_keyboard()
            self.put("note", "[키보드] 종료 → Get Joint 로 전환.\n")
        if self._busy():
            self.put("warn", "실행 중인 동작을 먼저 정지한 뒤 Get Joint 를 시작하세요.\n"); return
        self._stop_mirror()
        self._gj_q = None
        call = ("while True:\n"
                "            on_step(); q = mirror.latest()\n"
                f"            print({GJ_PREFIX!r} + (','.join(f'{{v:.3f}}' for v in q) if q is not None else '-'), flush=True)\n"
                "            time.sleep(.1)")
        self._start_sim_job("get_joint", "pass", call, mirror=True)
        if self.runner.is_running():
            self.gj_button.setText("Get Joint 종료")
            self.gj_joints.setText("● 켜짐 · 관절 피드백 기다리는 중…")
            self.gj_pad.setFocus()
            self.put("note", f"[Get Joint] 시작 · CAN {self.devices.can_interface} 관절 피드백 읽는 중.\n")

    def _get_joint_ended(self):
        self._gj_q = None
        self.gj_button.setText("Get Joint 시작")
        self.gj_joints.setText("○ 꺼짐")

    def _gj_on_output(self, text: str) -> bool:
        line = text.strip()
        if not line.startswith(GJ_PREFIX):
            return False
        values = line[len(GJ_PREFIX):]
        try:
            self._gj_q = None if values == "-" else [float(v) for v in values.split(",")]
        except ValueError:
            self._gj_q = None
        self.gj_joints.setText("● 켜짐 · 관절 피드백 없음 (PiPER CAN 연결 확인)" if self._gj_q is None else
                               "● 켜짐  " + " ".join(f"J{i + 1} {v:7.2f}" for i, v in enumerate(self._gj_q)))
        return True

    def _on_gj_key(self, event):
        if event.key() not in (Qt.Key_Return, Qt.Key_Enter) or not self._gj_active():
            return
        if self._gj_q is None:
            self.put("warn", "[Get Joint] 관절값을 아직 못 받았습니다.\n"); return
        q = list(self._gj_q)   # Enter 순간 값으로 고정
        rail = _load_rail() if LINK.connected else None   # 멈춰 있을 때 저장된 레일 위치 (이동 중·미연결이면 None)
        text = " ".join(f"{v:.2f}" for v in q) + (f" · 레일 {rail:g} mm" if rail is not None else " · 레일 위치 모름 (기록 안 함)")
        name, ok = QInputDialog.getText(self, "관절값 저장", f"별칭 입력\n{text}")
        self.gj_pad.setFocus()
        if not ok or not name.strip():
            self.put("note", "[Get Joint] 저장 취소.\n"); return
        if (JOINTS_DIR / f"{name.strip()}.json").exists() and QMessageBox.question(
                self, "덮어쓰기", f"'{name.strip()}' 이 이미 있습니다. 덮어쓸까요?") != QMessageBox.Yes:
            return
        try:
            path = save_joint(name, q, rail)
        except (OSError, ValueError) as error:
            self.put("err", f"[Get Joint] 저장 실패 · {error}\n"); return
        self.put("done", f"[Get Joint] 저장 → joints/{path.name}: {text}\n")
