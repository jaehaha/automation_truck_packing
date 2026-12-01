"""face_reach.py 의 독립 검산 — cuRobo 없이 numpy FK + scipy least squares (시작점 여러 개) 로 같은 목표를 다시 푼다.

    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/fixed_rail/cross_check.py [--tool x+] [--offsets 550 450 575 250 0 150]

offset 마다 벽에서 40 mm 안쪽 칸 중에서
  (가) cuRobo 가 roll 넷 다 못 푼 칸 (벽 검사 포함)  → 정말 안 되는지
  (나) cuRobo 가 푼 칸                              → 검산도 푸는지
를 최대 SAMPLE 칸씩 골라 roll 넷을 모두 푼다. 풀림 기준: 관절 한계 안, 위치 0.5 mm, 방향 0.3°.
검산은 자기 충돌을 보지 않는다. "벽 안" 은 common.inside_walls (face_reach 와 같은 검사).
"""
import argparse
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.optimize import least_squares

import common as C

STARTS, SAMPLE = 40, 60


def _residual(q, T, w_rot):
    F = C.fk(q)[0, 5]
    return np.r_[F[:3, 3] - T[:3, 3], w_rot * cv2.Rodrigues(F[:3, :3].T @ T[:3, :3])[0].ravel()]


def solve_cell(args):
    """한 칸 (roll 넷) → (IK 가 풀린 roll 수, 벽 안 해가 있는 roll 수)."""
    Ts, seed = args
    rng = np.random.default_rng(seed)
    n_ik = n_env = 0
    for T in Ts:
        found = inside = False
        for _ in range(STARTS):
            q0 = rng.uniform(C.JOINT_LO, C.JOINT_HI)
            r = least_squares(_residual, q0, args=(T, 0.2), bounds=(C.JOINT_LO, C.JOINT_HI), xtol=1e-12, ftol=1e-12)
            e = _residual(r.x, T, 1.0)
            pos, rot = np.linalg.norm(e[:3]) * 1000, np.degrees(np.linalg.norm(e[3:]))
            if pos < 0.5 and rot < 0.3:
                found = True
                if C.inside_walls(C.fk(r.x))[0]:
                    inside = True
                    break
        n_ik += found
        n_env += inside
    return n_ik, n_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", default="x+")
    ap.add_argument("--offsets", type=int, nargs="+", default=[550, 450, 575, 250, 0, 150])
    ap.add_argument("--sample", type=int, default=SAMPLE, help="종류별로 검산할 칸 수 (실패 칸을 다 보려면 크게)")
    a = ap.parse_args()
    data = np.load(C.HERE / f"face_reach_{a.tool}.npz")
    offsets, env = list(data["offsets"]), data["env"]
    inset = (np.abs(C.YS) <= C.Y_HALF - 40)[:, None] & ((C.HS >= 40) & ((C.HS <= C.ZONE_H - 40) | (a.tool == "down")))[None, :]
    rng = np.random.default_rng(0)
    print(f"공구 {a.tool}, 시작점 {STARTS} 개/roll, 벽에서 40 mm 안쪽 칸만. 검산은 자기 충돌을 보지 않는다.\n")
    with Pool() as pool:
        for off in a.offsets:
            any_env = env[offsets.index(off)].any(-1) > 0
            Ts, idx = C.flange_goals(a.tool, off)
            by_cell = {}
            for T, (iy, ih, ir) in zip(Ts, idx):
                by_cell.setdefault((iy, ih), []).append(T)
            for name, mask in (("cuRobo 실패", inset & ~any_env), ("cuRobo 성공", inset & any_env)):
                cells = np.argwhere(mask)
                pick = cells[rng.permutation(len(cells))[:a.sample]]
                if not len(pick):
                    print(f"offset {off:+4d} {name}: 해당 칸 없음")
                    continue
                res = pool.map(solve_cell, [(by_cell[tuple(c)], int(off * 1000 + i)) for i, c in enumerate(pick)])
                ik_any = sum(r[0] > 0 for r in res)
                env_any = sum(r[1] > 0 for r in res)
                line = (f"offset {off:+4d} {name}: {len(cells):3d} 칸 중 {len(pick):2d} 칸 검산 → "
                        f"IK 풀림 {ik_any:2d}, 벽 안 해 있음 {env_any:2d}")
                if name == "cuRobo 실패":
                    flipped = [f"(y={C.YS[c[0]]:+d}, h={C.HS[c[1]]})" for c, r in zip(pick, res) if r[1] > 0]
                    if len(pick) == len(cells):
                        line += (f" | 합치면 (cuRobo 성공 + 검산만 푼 칸) {inset.sum() - len(cells) + env_any}"
                                 f"/{inset.sum()} = {100 * (inset.sum() - len(cells) + env_any) / inset.sum():.1f}%")
                    if flipped:
                        line += " | 검산만 푼 칸: " + " ".join(flipped)
                print(line, flush=True)


if __name__ == "__main__":
    main()
