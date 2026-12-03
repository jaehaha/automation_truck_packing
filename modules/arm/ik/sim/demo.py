"""5제약 IK + 레일 보상으로 상자를 쌓는 과정을 프로젝트 MuJoCo 시뮬 (stacking.Stacker 모델) 에서 보여 준다.

    MUJOCO_GL=egl ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/sim/demo.py          → demo.mp4, demo.log, frame_*.png
    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/sim/demo.py --view                 → MuJoCo 뷰어 창에서 실시간 재생

상자마다: 목표 접촉면 (월드 X, Y, Z) → unfixed_rail/test/rail_ik.npz lookup 에서 가장 가까운 칸의 해를 seed 로 5제약 해 곡선 위 격자점을 고르고
(레일 창 안, 벽 안, −50 mm 삽입 여유, σ_min 최대) → 정확한 목표로 다시 풀어 s = X − 0.21 − tcp_x(q) 로 레일 위치 역산.
동작: 이동 자세 → 레일 s 로 → pre-place (접촉면 −40 mm, 관절 보간: 이 구간은 이 방법이 계획하지 않는 것, 예시용) → 5 mm 씩 +x 삽입 (고정 s, 이어 풀기)
→ 놓기 → −x 후퇴 → 이동 자세. 확인은 MuJoCo 가 한다: tcp 사이트 위치·공구축 오차, 접촉 (Stacker.free: 팔·든 상자 vs 쌓인 상자·칸막이·끝벽).
모델값 사용: tcp = link6 +z 0.1475 m (실험의 160 mm 와 다름 — 공구축 = x 라 레일이 흡수), 바닥판 윗면 z 0.040 (문서 0.052 와 다름), 칸막이 x 1.261 (실측 깊이 1220), 옆벽 없음.
상자: stacking.BOXES[6] = 160×160×100 (boxTable 의 box_no 5). 컵은 160×160 면, 깊이 100 이 x 방향.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "xyz")]
import planner as P                     # noqa: E402  5제약 IK 후보 (xyz/planner.py; common, rail_ik 경로도 잡는다)
import common as C                      # noqa: E402  FK, 치수, 벽 검사 (베이스 좌표)
import rail_ik as RK                    # noqa: E402  pin_solve (삽입 경로 이어 풀기)
from stacking import BOXES, CLEAR, FLOOR, LIFT_OFF, READY, TOL, Stacker  # noqa: E402

BOX = 6                                 # 160×160×100
L, Wd, Hd = BOXES[BOX]                  # held geom: l → 공구 x (월드 z), w → 공구 y (월드 −y), h → 공구 z (월드 +x, 깊이)
ORIGIN = np.array([0.21, 0.28, 0.672])
R_B = np.diag([1.0, -1.0, -1.0])        # 베이스 → 월드 회전 (x 축 180°)
PRE, STEP = 0.040, 0.005                # pre-place 거리, 삽입 step [m]
TRAVEL = READY[1:].copy()               # 이동 자세 = stacking.READY (프로젝트 값)
FPS, W, H = 30, 1280, 720
VIDEO = "demo.mp4"
TCP_Z = None                            # 모델에서 읽는다


def targets():
    """(접촉면 월드 X, Y, Z) 목록. 모델의 바닥 가로대가 x 1.20~1.24 를 차지하고 모서리 브래킷이 y 0.046 까지 나와 있어
    (칸막이 1.261 이 아니라) 상자 뒷면 ≤ 1.195, 160 mm 상자는 y 0.05~0.21 / 0.35~0.51 두 열만 들어간다.
    1층 (X 1.095): 2열 × 2단, 2층 (X 0.99): 가운데 열 2단, 입구 쪽 1개 (X 0.64, 레일 창 경계 근처)."""
    zs = [FLOOR + L / 2, FLOOR + L / 2 + L]
    t = [(1.195 - Hd, y, z) for z in zs for y in (0.13, 0.43)]
    t += [(1.195 - 2 * Hd - 0.005, 0.28, z) for z in zs]
    t += [(0.64, 0.28, zs[0])]
    return t


def solve_target(X, Y, Z, log):
    """→ [(s [m], q [rad], 접촉x [mm]), …] 좋은 순. xyz/planner.candidates (모델값 calib, tcp 는 모델에서 읽은 값)."""
    calib = dict(P.SIM_CALIB, tcp_mm=TCP_Z * 1000)
    return [(s / 1000.0, q, cx) for s, q, cx in P.candidates(X * 1000, Y * 1000, Z * 1000, calib, log)]


class Show:
    def __init__(self, view: bool, n_box: int):
        global TCP_Z
        self.st = Stacker([BOX] * n_box)
        self.m, self.d = self.st.m, self.st.d
        TCP_Z = float(self.m.site_pos[self.st.tcp][2])
        self.gid = self.st.held_ids[(BOX, 0)]
        self.view, self.held = view, None
        self.caption, self.frames, self.shots, self.why = "", 0, [], ""
        self.mark = None                        # 목표점 월드 [m] → 빨간 구로 그린다
        self.tick = None                        # 뷰어 모드에서 프레임마다 부르는 콜백 (tk 패널 갱신용)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0.95, 0.30, 0.30); self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.6, 60, -15
        if view:
            self.viewer = mujoco.viewer.launch_passive(self.m, self.d)
            self.viewer.cam.lookat[:] = self.cam.lookat; self.viewer.cam.distance = self.cam.distance
            self.viewer.cam.azimuth, self.viewer.cam.elevation = self.cam.azimuth, self.cam.elevation
        else:
            from PIL import Image, ImageDraw, ImageFont
            self.PIL = (Image, ImageDraw, ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf", 26))
            self.m.vis.global_.offwidth, self.m.vis.global_.offheight = W, H
            self.r = mujoco.Renderer(self.m, height=H, width=W)
            self.ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(HERE / VIDEO)],
                                       stdin=subprocess.PIPE)

    def frame(self, n=1, shot=None):
        if self.held is not None:
            self.st.carry_box(self.held, self.gid)
        mujoco.mj_forward(self.m, self.d)
        if self.view:
            with self.viewer.lock():
                self.viewer.user_scn.ngeom = 0; self._draw_mark(self.viewer.user_scn)
            for _ in range(n):
                self.viewer.sync()
                if self.tick:
                    self.tick()
                time.sleep(1 / FPS)
            return
        self.r.update_scene(self.d, camera=self.cam); self._draw_mark(self.r.scene)
        Image, ImageDraw, font = self.PIL
        im = Image.fromarray(self.r.render()); dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([0, H - 100, W, H], fill=(0, 0, 0, 170))
        for i, line in enumerate(self.caption.split("\n")[:2]):
            dr.text((24, H - 90 + 40 * i), line, font=font, fill=(255, 255, 255))
        raw = np.asarray(im.convert("RGB"))
        if shot:
            im.save(HERE / f"frame_{shot}.png"); self.shots.append(shot)
        for _ in range(n):
            self.ff.stdin.write(raw.tobytes())
        self.frames += n

    def _draw_mark(self, scn):
        if self.mark is None or scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.008), np.asarray(self.mark, float), np.eye(3).ravel(), np.array([1, 0, 0, 1], np.float32))
        scn.ngeom += 1

    def pose(self, s, q):
        self.d.qpos[0], self.d.qpos[1:7] = s, q

    def move(self, s1, q1, seconds, check_held=-1):
        """지금 → (s1, q1) 관절 선형 보간. → 경로 중 충돌 없는가 (Stacker.free, 들고 있으면 든 상자 포함)."""
        s0, q0 = float(self.d.qpos[0]), self.d.qpos[1:7].copy()
        n, ok, self.why = max(2, int(seconds * FPS)), True, ""
        for t in np.linspace(0, 1, n)[1:]:
            qq = np.r_[s0 + (s1 - s0) * t, q0 + (q1 - q0) * t]
            if self.held is not None:
                self.st._hide(self.held)                     # 표시용 mocap 상자는 검사에서 빼고 (held geom 이 대신한다) 프레임에서 다시 붙인다
            f = self.st.free(qq, check_held)
            if not f and ok:
                self.why = f" (처음 걸린 곳 t={t:.2f}: {self.offenders()})"
            ok &= f; self.pose(qq[0], qq[1:]); self.frame()
        return ok

    def offenders(self):
        """직전 free() 의 접촉 중 기준에 걸린 (geom, geom, dist mm) — free 가 qpos·접촉을 남겨 둔 상태에서 부른다."""
        m, st, out = self.m, self.st, []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            need = st.clear if st.clear is not None and (st._isbox[c.geom1] or st._isbox[c.geom2]) else -TOL
            if c.dist < need:
                name = lambda g: m.geom(g).name or f"{m.body(m.geom_bodyid[g]).name}#{g}"
                out.append((name(c.geom1), name(c.geom2), round(c.dist * 1000, 1)))
        return out[:3]

    def tcp_err(self, X, Y, Z):
        """MuJoCo 로 본 tcp 위치 오차 [mm], 공구축 (link6 +z) 과 월드 +x 사이 각 [deg]."""
        mujoco.mj_forward(self.m, self.d)
        p = self.d.site_xpos[self.st.tcp]; zax = self.d.xmat[self.m.body("link6").id].reshape(3, 3)[:, 2]
        return np.linalg.norm(p - (X, Y, Z)) * 1000, np.degrees(np.arccos(np.clip(zax[0], -1, 1)))

    def close(self):
        if self.view:
            self.viewer.close()
        else:
            self.ff.stdin.close(); self.ff.wait()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--view", action="store_true"); a = ap.parse_args()
    T = targets()
    sh = Show(a.view, len(T))
    log = [f"demo.py — 상자 {BOX} {L*1000:.0f}×{Wd*1000:.0f}×{Hd*1000:.0f} mm, tcp {TCP_Z*1000:.1f} mm (모델), 바닥 {FLOOR} m, pre-place {PRE*1000:.0f} mm, 삽입 step {STEP*1000:.0f} mm"]
    sh.pose(0.0, TRAVEL); sh.caption = "5제약 IK + 레일 보상 — 이동 자세에서 시작"; sh.frame(FPS)
    placed = 0
    for i, (X, Y, Z) in enumerate(T):
        log.append(f"\n상자 {i+1}: 접촉면 X {X:.3f} Y {Y:.3f} Z {Z:.3f}  (상자 x {X:.3f}~{X+Hd:.3f})")
        yb, zb = 0.28 - Y, 0.672 - Z
        path = None
        for s, q, off in solve_target(X, Y, Z, log):
            # 삽입 경로: 고정 s, LIFT_OFF 만큼 띄운 높이에서 접촉면 −40 → 0 을 5 mm 씩 이어 풀기 (seed = 직전 해), 마지막에 내린다
            path, qk = [], q
            for dx in np.arange(-PRE, 1e-9, STEP)[::-1]:
                qk = RK.pin_solve(qk, np.array([off / 1000.0 + dx, yb, zb - LIFT_OFF]))
                if qk is None or not C.inside_walls(C.fk(qk))[0]:
                    break
                path.append(qk)
            if len(path) == int(round(PRE / STEP)) + 1:
                log.append(f"  채택 접촉x {off:+.1f} mm, s = {s*1000:.0f} mm")
                break
            log.append(f"  접촉x {off:+.1f}: 삽입 경로 이어 풀기 실패 ({len(path)} 점) → 다음 후보"); path = None
        if path is None:
            sh.caption = f"상자 {i+1}: X {X*1000:.0f} — 해 없음"; sh.frame(FPS); continue
        path = path[::-1]                                          # pre-place → 목표
        jumps = np.degrees(np.abs(np.diff(path + [q], axis=0)).max(1))
        q_pre = path[0]
        # 1) 레일 + 이동 자세 → pre-place (관절 보간, 예시용)
        sh.held = i; sh.st._hold(sh.gid)
        sh.caption = f"상자 {i+1}/{len(T)}: 목표 X {X*1000:.0f}, Y {Y*1000:.0f}, Z {Z*1000:.0f} mm → 레일 s = {s*1000:.0f} mm (역산)\n이동 자세 → pre-place -40 mm (관절 보간, 이 구간은 이 방법이 계획하지 않음: 예시)"
        ok_transit = sh.move(s, q_pre, 2.0, check_held=sh.gid)
        e_pre = sh.tcp_err(X - PRE, Y, Z + LIFT_OFF)
        log.append(f"  이동→pre-place 관절 보간 충돌 없음: {ok_transit}{sh.why} | pre-place tcp 오차 {e_pre[0]:.2f} mm, 축 {e_pre[1]:.2f}°")
        sh.frame(FPS // 2, shot=f"{i+1}_pre" if i in (0, 6) else None)
        # 2) 삽입 (고정 s)
        sh.caption = f"상자 {i+1}: 삽입 +x 40 mm - 레일 고정, 5 mm 마다 IK 이어 풀기 (관절 점프 최대 {jumps.max():.1f}°)"
        ok_ins, sh.st.clear = True, None                           # 맞닿음 허용 (TOL 이상 파고들면 충돌)
        for qq in path[1:]:
            ok_ins &= sh.move(s, qq, 0.12, check_held=sh.gid)
        sh.caption = f"상자 {i+1}: {LIFT_OFF*1000:.0f} mm 내려 놓기"
        ok_ins &= sh.move(s, q, 0.3, check_held=sh.gid)
        err = sh.tcp_err(X, Y, Z)
        n_con = sh.d.ncon
        log.append(f"  삽입 ({LIFT_OFF*1000:.0f} mm 띄움) + 내려놓기 충돌 없음: {ok_ins}{sh.why} | 목표 tcp 오차 {err[0]:.2f} mm, 축 {err[1]:.2f}° | 관절 점프 중앙값 {np.median(jumps):.1f}° 최대 {jumps.max():.1f}° | 접촉 수 {n_con}")
        sh.caption = (f"상자 {i+1}: 도착 - MuJoCo tcp 오차 {err[0]:.2f} mm, 공구축 {err[1]:.2f}°, 삽입 충돌 {'없음' if ok_ins else '있음'}\n"
                      f"(이동 구간 관절 보간 충돌 {'없음' if ok_transit else '있음'}: 예시 구간)")
        sh.frame(FPS, shot=f"{i+1}_place" if i in (0, 3, 5, 6) else None)
        # 3) 놓기: 상자를 그 자리에 두고 (장애물) 후퇴
        sh.st.carry_box(i, sh.gid); sh.held = None; sh.st._hold(-1); placed += 1
        sh.caption = f"상자 {i+1}: 흡착 OFF → -x 후퇴 → 이동 자세"
        ok_ret = all(sh.move(s, qq, 0.08) for qq in path[::-1])
        why_ret = sh.why
        sh.st.clear = CLEAR
        ok_back = sh.move(s, TRAVEL, 1.2)
        log.append(f"  후퇴 충돌 없음: {ok_ret}{why_ret}, 이동 자세 복귀 충돌 없음: {ok_back}{sh.why}")
        log.append(f"  q [deg] = {np.round(np.degrees(q), 1).tolist()}")
    sh.caption = f"끝 - {placed}/{len(T)} 상자. 레일 s 는 상자마다 해에서 역산"; sh.frame(FPS * 2, shot="end")
    sh.close()
    log.append(f"\n놓은 상자 {placed}/{len(T)}. 프레임 {sh.frames} ({sh.frames/FPS:.0f} s)")
    text = "\n".join(log); print(text); (HERE / "demo.log").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
