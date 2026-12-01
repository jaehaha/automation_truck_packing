"""align IK 실험을 프로젝트 시뮬 (MuJoCo) 로 돌려 영상으로 만든다 (cuRobo, GPU):

    MUJOCO_GL=egl ~/miniconda3/envs/capstone2/bin/python test/align/sim_video.py   →  test/align/align_ik_sim.mp4

장면 3개 — 상자·마커는 월드에 고정하고 레일만 바꾼다 (d = 마커가 가르칠 때보다 베이스 x 로 떨어진 거리):
  d = 0     approach_to_buffer → 가르친 관측 자세 → 접촉 자세 (target_marker.json 의 관절값 재생)
  d = ±200  approach_to_buffer → skills.solve_ik(관측 목표) 호출 → (참고) 관절 한계 안에서 목표에 가장 가까운 자세

초록 반투명 구·막대 = align 이 가야 하는 플랜지·흡착컵 목표 (가르친 자세를 마커 위치에 맞춰 옮긴 것).
마커 검출은 하지 않는다 — 목표는 기하로 계산한다. 화면의 마커는 표시용 사각형이다.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "modules" / "arm"), str(ROOT / "manager")]
import skills                                    # noqa: E402
from arm import JOINT_HI, JOINT_LO, MotionFault  # noqa: E402
from robot import Robot                          # noqa: E402
from stacking import Stacker                     # noqa: E402

W, H, FPS = 1280, 720, 30
RAIL_TAUGHT = 0.60                               # d = 0 일 때 레일 [m] — 경로 끝 자세가 프레임 안에 들어오는 값
OUT = Path(__file__).with_name("align_ik_sim.mp4")
FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
BOARD_TOP = 0.040                                # 바닥 판 윗면 (월드 z)

saved = json.loads(skills.TARGET_MARKER.read_text(encoding="utf-8"))
Q_VIEW, Q_CONTACT = np.array(saved["q_deg"], float), np.array(saved["contact_q_deg"], float)
Q_END = skills.APPROACH_TO_BUFFER_PATH_DEG[-1]


def nearest_pose(T, q0_deg) -> np.ndarray:
    """관절 한계 안에서 플랜지 목표 T 에 가장 가까운 관절각 [deg] (위치 m + 0.2·방향 rad 의 least squares)."""
    def residual(q):
        P = skills.flange_pose(np.degrees(q))
        return np.r_[P[:3, 3] - T[:3, 3], 0.2 * cv2.Rodrigues(P[:3, :3].T @ T[:3, :3])[0].ravel()]
    best = None
    rng = np.random.default_rng(0)
    for seed in [np.radians(q0_deg), np.radians(Q_VIEW)] + [rng.uniform(JOINT_LO, JOINT_HI) for _ in range(60)]:
        r = least_squares(residual, np.clip(seed, JOINT_LO + 1e-6, JOINT_HI - 1e-6), bounds=(JOINT_LO, JOINT_HI))
        if best is None or r.cost < best.cost:
            best = r
    return np.degrees(best.x)


class Stage:
    def __init__(self):
        self.s = Stacker([1])
        self.m, self.d = self.s.m, self.s.d
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = W, H
        self.renderer = mujoco.Renderer(self.m, height=H, width=W)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0.62, 0.28, 0.36)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.75, -62.0, -14.0
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(OUT)], stdin=subprocess.PIPE)
        self.title, self.caption, self.color = "", "", (255, 255, 255)
        self.goal = None                         # (플랜지 월드 xyz, 컵 끝 월드 xyz) 또는 None
        self.frames, self.max_contacts = 0, 0
        # 가르친 자세의 월드 좌표 — 두 번째 MjData 로 FK (레일 = RAIL_TAUGHT)
        self.flange_view, self.tip_view = self.fk(RAIL_TAUGHT, Q_VIEW)
        self.flange_contact, self.tip_contact = self.fk(RAIL_TAUGHT, Q_CONTACT)
        self.marker = self.tip_contact.copy()    # 컵을 댄 곳 = 마커 중심 (상자 윗면)
        self.robot = Robot.sim(self.m, self.d, on_step=self.frame)

    def fk(self, rail, q_deg):
        d = mujoco.MjData(self.m)
        d.qpos[0], d.qpos[1:7] = rail, np.radians(q_deg)
        mujoco.mj_forward(self.m, d)
        return d.xpos[self.m.body("link6").id].copy(), d.site_xpos[self.s.tcp].copy()

    def _add(self, kind, size, pos, rgba, mat=np.eye(3)):
        scene = self.renderer.scene
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.asarray(size, float), np.asarray(pos, float),
                            np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
        scene.ngeom += 1

    def _line(self, a, b, width, rgba):
        scene = self.renderer.scene
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float),
                             np.asarray(b, float))
        scene.ngeom += 1

    def frame(self, n=1):
        mujoco.mj_forward(self.m, self.d)
        self.max_contacts = max(self.max_contacts, self.d.ncon)
        self.renderer.update_scene(self.d, camera=self.cam)
        box, mk = mujoco.mjtGeom.mjGEOM_BOX, self.marker
        height = mk[2] - BOARD_TOP
        self._add(box, [0.08, 0.08, height / 2], [mk[0], mk[1], BOARD_TOP + height / 2], [0.80, 0.62, 0.40, 1])   # 상자
        self._add(box, [0.045, 0.045, 0.0006], [mk[0], mk[1], mk[2] + 0.0006], [1, 1, 1, 1])                       # 마커 여백
        self._add(box, [0.035, 0.035, 0.0006], [mk[0], mk[1], mk[2] + 0.0014], [0.05, 0.05, 0.05, 1])              # 마커 (표시용)
        if self.goal is not None:
            flange, tip = self.goal
            self._add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.028, 0, 0], flange, [0.1, 0.9, 0.3, 0.55])
            self._line(flange, tip, 0.010, [0.1, 0.9, 0.3, 0.55])
            now = self.d.xpos[self.m.body("link6").id]
            if np.linalg.norm(now - flange) > 0.004:
                self._line(now, flange, 0.004, [1.0, 0.25, 0.2, 0.9])
        image = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(image, "RGBA")
        draw.rectangle([0, 0, W, 64], fill=(0, 0, 0, 170))
        draw.text((24, 14), self.title, font=ImageFont.truetype(FONT, 32), fill=(255, 255, 255))
        draw.rectangle([0, H - 110, W, H], fill=(0, 0, 0, 170))
        y = H - 98
        for line in self.caption.split("\n"):
            draw.text((24, y), line, font=ImageFont.truetype(FONT, 27), fill=self.color)
            y += 38
        data = np.asarray(image.convert("RGB")).tobytes()
        for _ in range(n):
            self.ffmpeg.stdin.write(data)
        self.frames += n

    def say(self, caption, seconds=0.0, color=(255, 255, 255)):
        self.caption, self.color = caption, color
        if seconds:
            self.frame(int(seconds * FPS))

    def move(self, *q_deg_list, rail=None):
        """지금 자세에서 관절각들을 차례로 (프로젝트의 Robot.follow — 한 step 이 한 프레임)."""
        state = self.robot.state()
        rail = state.rail if rail is None else rail
        self.robot.follow([np.r_[state.rail, state.q]] + [np.r_[rail, np.radians(q)] for q in q_deg_list], speed=1e4)

    def flange_error_mm(self):
        return float(np.linalg.norm(self.d.xpos[self.m.body("link6").id] - self.goal[0]) * 1000)

    def close(self):
        self.ffmpeg.stdin.close()
        self.ffmpeg.wait()


def main():
    st = Stage()
    G_view = skills.flange_pose(Q_VIEW)

    for d_mm in (0, 200, -200):
        rail = RAIL_TAUGHT - d_mm / 1000.0       # 마커가 베이스 +x 로 d → 베이스(레일)는 -x 로 d
        st.title = (f"d = {d_mm:+d} mm — 마커가 가르친 자리{'에 있음' if d_mm == 0 else '에서 x 로 200 mm 떨어짐'}"
                    f"  (레일 {rail * 1000:.0f} mm)")
        st.goal = None
        st.d.qpos[0], st.d.qpos[1:7] = rail, np.radians(skills.MV_POS_DEG)
        st.say("mv_pos 자세에서 시작", 1.2)
        st.say("approach_to_buffer — 저장된 경로를 한 행씩 이동")
        skills.approach_to_buffer(st.robot, speed=1e4)
        st.goal = (st.flange_view, st.tip_view)
        st.say("경로 끝 (관측 자세).  초록 = align 이 가야 하는 플랜지·컵 목표\n"
               f"빨간 선 = 지금 플랜지에서 목표까지 {st.flange_error_mm():.0f} mm", 2.5)

        target = G_view.copy()
        target[0, 3] += d_mm / 1000.0
        try:
            q_goal = skills.solve_ik(target, Q_VIEW)
            verdict = f"skills.solve_ik(관측 목표): 해 있음 {np.round(q_goal, 1)}"
            print(f"d={d_mm:+d}: {verdict}")
            st.say(verdict + "\n가르친 관측 자세로 이동 (경로 1행을 거쳐 되돌아감)", 1.5, (140, 255, 160))
            st.move(skills.APPROACH_TO_BUFFER_PATH_DEG[0], q_goal)
            st.say(f"관측 자세 도착 — 플랜지 오차 {st.flange_error_mm():.1f} mm", 1.5, (140, 255, 160))
            st.goal = (st.flange_contact, st.tip_contact)
            hover, contact = skills.contact_flange_goals(G_view, G_view, skills.flange_pose(Q_CONTACT))
            q_ref = q_goal + Q_CONTACT - Q_VIEW
            try:
                skills.solve_ik(hover, q_ref)
                hover_note = "호버: 해 있음"
            except MotionFault as fault:
                hover_note = f"호버 (접촉 20 mm 위): MotionFault — {fault}"
            print(f"d={d_mm:+d}: {hover_note}")
            st.say(hover_note + "\n→ 실제 align_real 은 여기서 멈춘다", 3.0, (255, 120, 110))
            q_contact = skills.solve_ik(contact, q_ref)
            st.say("(참고) 호버를 건너뛰고 접촉 자세로 — solve_ik(접촉 목표) 는 풀린다")
            st.move(q_contact)
            st.say(f"접촉 자세 도착 — 컵 끝이 마커 중심에서 "
                   f"{np.linalg.norm(st.d.site_xpos[st.s.tcp] - st.marker) * 1000:.1f} mm", 2.5, (140, 255, 160))
        except MotionFault as fault:
            print(f"d={d_mm:+d}: MotionFault — {fault}")
            st.say(f"skills.solve_ik(관측 목표): MotionFault\n{fault}", 3.5, (255, 120, 110))
            q_near = nearest_pose(target, Q_VIEW)
            st.say("(참고 — align 동작이 아님) 관절 한계 안에서 목표에 가장 가까운 자세로 가 본다")
            st.move(skills.APPROACH_TO_BUFFER_PATH_DEG[0], q_near)
            print(f"d={d_mm:+d}: 가장 가까운 자세 {np.round(q_near, 1)} · 남은 거리 {st.flange_error_mm():.0f} mm")
            st.say(f"(참고) 가장 가까운 자세 — 목표까지 아직 {st.flange_error_mm():.0f} mm (빨간 선)\n"
                   f"관절 {np.round(q_near, 1)}", 3.5, (255, 200, 110))
        print(f"d={d_mm:+d}: 이 장면까지 최대 접촉 수 {st.max_contacts}")
    st.close()
    print(f"저장: {OUT.relative_to(ROOT)} · {st.frames} 프레임 · {st.frames / FPS:.1f} s")


if __name__ == "__main__":
    main()
