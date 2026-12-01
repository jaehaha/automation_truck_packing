"""ik_reach.py 의 독립 검산 — cuRobo 없이 piper_sdk FK + scipy least squares (시작점 202개) 로 같은 목표를 푼다:

    ~/miniconda3/envs/capstone2/bin/python test/align/cross_check.py

풀림 기준: 관절 한계 (JOINT_LO/HI) 안에서 위치 0.5 mm, 방향 0.3° 이내. 안 풀리면 가장 가까이 간 해의 남은 오차를 적는다.
  1) 가르친 관측·접촉 자세를 베이스 x 로 d mm 옮긴 목표
  2) 가르친 접촉 자세에서 수직으로 위 (호버)
  3) ik_reach.py 도달 지도의 몇 칸 (공구가 아래를 보는 자세)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "arm"))
import skills                                   # noqa: E402
from arm import JOINT_HI, JOINT_LO              # noqa: E402
from piper_sdk import C_PiperForwardKinematics  # noqa: E402

_FK = C_PiperForwardKinematics()
saved = json.loads(skills.TARGET_MARKER.read_text(encoding="utf-8"))
Q_VIEW, Q_CONTACT = np.array(saved["q_deg"], float), np.array(saved["contact_q_deg"], float)


def residual(q, T, w_rot=0.2):
    P = skills._pose_from_sdk(_FK.CalFK(list(q))[-1])
    return np.r_[P[:3, 3] - T[:3, 3], w_rot * cv2.Rodrigues(P[:3, :3].T @ T[:3, :3])[0].ravel()]


def solve(T, rng) -> str:
    seeds = [np.radians(Q_VIEW), np.radians(Q_CONTACT)] + [rng.uniform(JOINT_LO, JOINT_HI) for _ in range(200)]
    solved, best = [], (1e9, 0.0)
    for seed in seeds:
        r = least_squares(residual, np.clip(seed, JOINT_LO + 1e-6, JOINT_HI - 1e-6), args=(T,),
                          bounds=(JOINT_LO, JOINT_HI), xtol=1e-13, ftol=1e-13)
        e = residual(r.x, T, 1.0)
        pos, rot = np.linalg.norm(e[:3]) * 1000, np.degrees(np.linalg.norm(e[3:]))
        if pos < 0.5 and rot < 0.3:
            solved.append(np.degrees(r.x))
        if pos + 3 * rot < best[0] + 3 * best[1]:
            best = (pos, rot)
    if not solved:
        return f"안 풀림 — 가장 가까운 해의 오차 {best[0]:6.1f} mm, {best[1]:4.1f}°"
    S = np.array(solved)
    return f"풀림 ({len(S)}/{len(seeds)} 시작점) — 가르친 관측 자세에 가장 가까운 해 {np.round(S[np.abs(S - Q_VIEW).max(1).argmin()], 1)}"


def main():
    rng = np.random.default_rng(0)
    G_view, G_contact = skills.flange_pose(Q_VIEW), skills.flange_pose(Q_CONTACT)
    print("1) 가르친 자세를 x 로 d mm 옮긴 목표")
    for name, G in (("관측", G_view), ("접촉", G_contact)):
        for d in (0, 10, -10, 25, -25, 50, -50, 100, -100, 200, -200):
            T = G.copy()
            T[0, 3] += d / 1000
            print(f"  {name} d={d:+4d}: {solve(T, rng)}")
    print("2) 가르친 접촉 자세에서 수직으로 위 (호버, d = 0)")
    for up in (2, 5, 10, 20):
        T = G_contact.copy()
        T[:3, 3] += skills.UP_IN_BASE * up / 1000
        print(f"  위로 {up:2d} mm: {solve(T, rng)}")
    print("3) 도달 지도의 칸 — 공구가 아래를 보는 자세 Ry(기울기), y = 0")
    for z, tilt, x in ((350, 0, 0), (350, 0, -500), (350, 10, 0), (350, 10, 100),
                       (500, 0, -400), (500, 0, -200), (500, 0, 0), (500, 0, 200), (500, 0, 400), (500, 10, 200)):
        t = np.radians(tilt)
        T = np.eye(4)
        T[:3, :3] = [[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]
        T[:3, 3] = [x / 1000, 0, z / 1000]
        print(f"  z={z} 기울기={tilt:+3d}° x={x:+5d}: {solve(T, rng)}")


if __name__ == "__main__":
    main()
