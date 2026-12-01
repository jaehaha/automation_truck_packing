"""레일 offset 을 하나로 고정하면, 그 베이스 위치에서 y-z 단면 (안쪽 면 하나) 전체에 공구를 면에 수직으로 댈 수 있나.

    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/fixed_rail/face_reach.py            # 공구 +x (면에 수직)
    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/fixed_rail/face_reach.py --tool down  # 공구 아래 (참고)

offset = 베이스 원점에서 흡착컵 접촉면까지의 x 거리 (접촉점 x − 베이스 x). 플랜지 목표는 접촉점에서 공구축 반대로 160 mm.
면 = 베이스 y −240 ~ +240, 바닥판 위 높이 0 ~ 568 mm, 20 mm 격자. 공구축 둘레 회전 (roll) 은 0/90/180/270° 넷을 본다.
IK = skills.solve_ik 와 같은 cuRobo 설정 (자기 충돌만), 배치로 푼다. 해는 numpy FK 로 검산하고, 벽 안쪽인지 따로 본다.
출력: face_reach_<tool>.csv (offset·y·h·roll 별 해 수), face_reach_<tool>.png (지도), 표는 화면 (→ .log).
"""
import argparse
import csv

import numpy as np

import common as C
from common import skills

BATCH, SEEDS = 1000, 32
FK_TOL_MM, FK_TOL_DEG = 1.0, 0.5
_ik = None


def solve(Ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """플랜지 목표 [n,4,4] → (한계 안 + FK 검산 통과 해 수 [n], 그중 벽 안쪽인 해 수 [n])."""
    global _ik
    import torch
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.types import GoalToolPose, Pose
    if _ik is None:
        _ik = InverseKinematics(InverseKinematicsCfg.create(robot=str(skills.CUROBO_ROBOT_YML), num_seeds=SEEDS,
                                                            max_batch_size=BATCH))
    n_ik, n_env = np.zeros(len(Ts), int), np.zeros(len(Ts), int)
    quat = np.array([skills._rot_to_quat_wxyz(T[:3, :3]) for T in Ts])
    for s in range(0, len(Ts), BATCH):
        sl = np.arange(s, min(s + BATCH, len(Ts)))
        pad = np.r_[sl, np.full(BATCH - len(sl), sl[-1])]          # 배치 크기를 고정 (CUDA 그래프)
        goal = Pose(position=torch.tensor(Ts[pad, :3, 3], device="cuda", dtype=torch.float32),
                    quaternion=torch.tensor(quat[pad], device="cuda", dtype=torch.float32))
        res = _ik.solve_pose(GoalToolPose.from_poses({_ik.tool_frames[0]: goal}, num_goalset=1), return_seeds=SEEDS)
        ok = res.success.detach().cpu().numpy().reshape(BATCH, SEEDS)[:len(sl)]
        q = res.js_solution.position.detach().cpu().numpy().reshape(BATCH, SEEDS, -1)[:len(sl), :, :6].astype(float)
        links = C.fk(q.reshape(-1, 6))
        pos, rot = C.pose_error(links[:, 5], np.repeat(Ts[sl], SEEDS, axis=0))
        good = (ok.reshape(-1) & (pos < FK_TOL_MM) & (rot < FK_TOL_DEG)
                & (q.reshape(-1, 6) >= C.JOINT_LO - 1e-5).all(1) & (q.reshape(-1, 6) <= C.JOINT_HI + 1e-5).all(1))
        n_ik[sl] = good.reshape(len(sl), SEEDS).sum(1)
        n_env[sl] = (good & C.inside_walls(links)).reshape(len(sl), SEEDS).sum(1)
    return n_ik, n_env


def region(inset: int, tool: str) -> np.ndarray:
    """[ny, nh] bool — 벽에서 inset 만큼 들어온 칸 (든 상자의 중심이 올 수 있는 곳). 공구 아래는 윗면이므로 위쪽은 안 줄인다."""
    y_ok = np.abs(C.YS) <= C.Y_HALF - inset
    h_ok = (C.HS >= inset) & ((C.HS <= C.ZONE_H - inset) | (tool == "down"))
    return y_ok[:, None] & h_ok[None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=list(C.TOOLS), default="x+")
    ap.add_argument("--offsets", type=int, nargs=3, default=(-300, 700, 25), metavar=("FROM", "TO", "STEP"))
    a = ap.parse_args()
    offsets = list(range(a.offsets[0], a.offsets[1] + 1, a.offsets[2]))
    ny, nh, nr = len(C.YS), len(C.HS), len(C.ROLLS)

    print(f"numpy FK ↔ piper_sdk FK 차이 최대 {C.check_fk_against_sdk():.4f} (mm 또는 deg)")
    print(f"공구 방향 {a.tool}, offset = 접촉점 x − 베이스 x, 플랜지 = 접촉점에서 공구축 반대로 {C.TOOL_LEN} mm")
    print(f"면: y {C.YS[0]} ~ {C.YS[-1]}, 높이 {C.HS[0]} ~ {C.HS[-1]} mm, {ny} × {nh} = {ny * nh} 칸, roll {C.ROLLS}")
    print(f"벽 검사: 팔꿈치·손목·플랜지 반지름 {C.R_ARM} mm 구가 |y| ≤ {C.Y_HALF}, 바닥, 장착면 안쪽 (여유 {C.WALL_SLACK} mm)\n")

    ik = np.zeros((len(offsets), ny, nh, nr), int)
    env = np.zeros_like(ik)
    for io, off in enumerate(offsets):
        Ts, idx = C.flange_goals(a.tool, off)
        n_ik, n_env = solve(Ts)
        ik[io][tuple(idx.T)], env[io][tuple(idx.T)] = n_ik, n_env

    with (C.HERE / f"face_reach_{a.tool}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["offset_mm", "y_mm", "h_mm", "roll_deg", "n_ik", "n_inside_walls"])
        for io, off in enumerate(offsets):
            for iy, y in enumerate(C.YS):
                for ih, h in enumerate(C.HS):
                    for ir, roll in enumerate(C.ROLLS):
                        w.writerow([off, y, h, roll, ik[io, iy, ih, ir], env[io, iy, ih, ir]])
    np.savez(C.HERE / f"face_reach_{a.tool}.npz", offsets=offsets, ik=ik, env=env, ys=C.YS, hs=C.HS)

    def pct(ok, inset):          # ok [ny, nh] bool
        m = region(inset, a.tool)
        return 100.0 * ok[m].mean()

    print("도달 비율 [%] — 'IK' 는 관절 한계·자기 충돌만, '벽' 은 거기에 벽 안쪽 검사까지. roll 넷 중 하나라도 되면 됨")
    print("칸 수: 면 전체 %d, 벽에서 40 mm 안쪽 %d, 80 mm 안쪽 %d" % tuple(region(i, a.tool).sum() for i in (0, 40, 80)))
    print(" offset | IK 전체  40   80 | 벽 전체  40   80 | 벽·40, roll 별 %s | 벽·40, roll 넷 다 | 접촉면 월드 X (레일 0~1000)"
          % "/".join(str(r) for r in C.ROLLS))
    score = []
    for io, off in enumerate(offsets):
        any_ik, any_env = ik[io].any(-1) > 0, env[io].any(-1) > 0
        per_roll = "/".join(f"{pct(env[io, :, :, ir] > 0, 40):3.0f}" for ir in range(nr))
        x0, x1 = C.BASE_X0 + C.RAIL_MM[0] + off, min(C.BASE_X0 + C.RAIL_MM[1] + off, C.ZONE_X[1])
        score.append(pct(any_env, 40))
        print(f" {off:+5d}  | {pct(any_ik, 0):5.1f} {pct(any_ik, 40):5.1f} {pct(any_ik, 80):5.1f} |"
              f" {pct(any_env, 0):5.1f} {pct(any_env, 40):5.1f} {pct(any_env, 80):5.1f} | {per_roll:>19s}   |"
              f" {pct((env[io] > 0).all(-1), 40):5.1f}            | X {max(x0, C.ZONE_X[0])} ~ {x1}")

    order = np.argsort(score)[::-1]
    m40 = region(40, a.tool)
    print("\n벽·40 mm 안쪽 기준 가장 좋은 offset: " + ", ".join(f"{offsets[i]:+d} ({score[i]:.1f}%)" for i in order[:5]))
    best_pair, best_cov = None, -1.0
    for i in range(len(offsets)):
        for j in range(i + 1, len(offsets)):
            cov = 100.0 * ((env[i].any(-1) > 0) | (env[j].any(-1) > 0))[m40].mean()
            if cov > best_cov:
                best_pair, best_cov = (offsets[i], offsets[j]), cov
    print(f"offset 두 개를 같이 쓸 때 가장 좋은 쌍: {best_pair[0]:+d}, {best_pair[1]:+d} → {best_cov:.1f}%")

    ever = (env.any(-1) > 0).any(0)
    print(f"어느 offset 으로도 안 되는 칸 (벽·40 mm 안쪽 {m40.sum()} 칸 중): {(m40 & ~ever).sum()} 칸"
          + "".join(f" (y={C.YS[iy]:+d}, h={C.HS[ih]})" for iy, ih in np.argwhere(m40 & ~ever)[:20]))

    print("\n높이별 — 그 높이의 줄 (벽·40 mm 안쪽 y 전부) 이 다 되는 offset 범위, 가장 많이 되는 offset")
    for ih in range(nh - 1, -1, -1):
        if not m40[:, ih].any():
            continue
        row = (env[:, :, ih].any(-1) > 0)[:, m40[:, ih]]            # [offset, y]
        full = [offsets[io] for io in range(len(offsets)) if row[io].all()]
        io = int(row.sum(1).argmax())
        print(f"  h={C.HS[ih]:3d} | " + (f"{full[0]:+d} ~ {full[-1]:+d} ({len(full)} 개)" if full else "없음").ljust(22)
              + f"| 최대 {offsets[io]:+d} 에서 {row[io].sum()}/{row.shape[1]} 칸")

    print("\n지도 (벽 검사 포함, roll 넷 중 되는 수: 0 = '.', 1~4). 위 = 높은 곳, 왼쪽 = 베이스 y −240 (월드 +y 쪽 벽)")
    for i in order[:3]:
        print(f"\noffset {offsets[i]:+d} mm")
        for ih in range(nh - 1, -1, -1):
            cells = "".join("." if c == 0 else str(c) for c in (env[i, :, ih] > 0).sum(-1))
            print(f"  h={C.HS[ih]:3d} |{cells}|")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [io for io, off in enumerate(offsets) if off % 50 == 0]
    cols = 7
    fig, axes = plt.subplots(-(-len(show) // cols), cols, figsize=(2.3 * cols, 2.9 * -(-len(show) // cols)))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, io in zip(axes.ravel(), show):
        ax.axis("on")
        im = ax.imshow((env[io] > 0).sum(-1).T, origin="lower", vmin=0, vmax=4, cmap="viridis",
                       extent=(-C.Y_HALF - 10, C.Y_HALF + 10, -10, C.ZONE_H + 10), aspect="equal")
        ax.set_title(f"offset {offsets[io]:+d}  ({score[io]:.0f}%)", fontsize=9)
        ax.tick_params(labelsize=6)
    fig.colorbar(im, ax=axes, shrink=0.6, label="rolls reachable (of 4), inside walls")
    fig.suptitle(f"tool {a.tool}: reachable cells on the y-z face per rail offset "
                 f"(x: base y mm, y: height above floor mm; % = cells inset 40 mm)", fontsize=10)
    fig.savefig(C.HERE / f"face_reach_{a.tool}.png", dpi=110, bbox_inches="tight")
    print(f"\n저장: face_reach_{a.tool}.csv / .npz / .png")


if __name__ == "__main__":
    main()
