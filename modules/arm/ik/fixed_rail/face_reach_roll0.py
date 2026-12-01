"""roll 을 하나로 고정 (기본 0° = 플랜지 x 축이 위) 하고, 손목이 뒤집힌 해 (|J4| 또는 |J6| > FLIP_DEG) 는 버린 채
offset 마다 y-z 면의 어디가 풀리는지 본다. 해가 있는 칸은 "정상 자세" 해 중 가장 보통인 것 (J4, J6 가 0 에 가까운 것) 을 기록한다.

    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/fixed_rail/face_reach_roll0.py [--roll 0] [--flip 90] [--offsets 50 700 25]

출력: face_reach_roll0.log (표), face_reach_roll0.npz (칸별 해), face_x+_roll0_offset_*.png (이 폴더) (지도)
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import common as C  # noqa: E402
from common import skills  # noqa: E402

BATCH, SEEDS = 1000, 32
FK_TOL_MM, FK_TOL_DEG = 1.0, 0.5
_ik = None


def goals(tool, offset, roll):
    Ts, idx = C.flange_goals(tool, offset)
    keep = idx[:, 2] == C.ROLLS.index(roll)
    return Ts[keep], idx[keep, :2]


def solve(Ts, flip_deg):
    """→ (IK 해 수 [n], 뒤집히지 않은 해 수 [n], 대표 해 [n, 6] deg (없으면 nan))."""
    global _ik
    import torch
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.types import GoalToolPose, Pose
    if _ik is None:
        _ik = InverseKinematics(InverseKinematicsCfg.create(robot=str(skills.CUROBO_ROBOT_YML), num_seeds=SEEDS,
                                                            max_batch_size=BATCH))
    n_ik, n_ok = np.zeros(len(Ts), int), np.zeros(len(Ts), int)
    rep = np.full((len(Ts), 6), np.nan)
    quat = np.array([skills._rot_to_quat_wxyz(T[:3, :3]) for T in Ts])
    for s in range(0, len(Ts), BATCH):
        sl = np.arange(s, min(s + BATCH, len(Ts)))
        pad = np.r_[sl, np.full(BATCH - len(sl), sl[-1])]
        goal = Pose(position=torch.tensor(Ts[pad, :3, 3], device="cuda", dtype=torch.float32),
                    quaternion=torch.tensor(quat[pad], device="cuda", dtype=torch.float32))
        res = _ik.solve_pose(GoalToolPose.from_poses({_ik.tool_frames[0]: goal}, num_goalset=1), return_seeds=SEEDS)
        ok = res.success.detach().cpu().numpy().reshape(BATCH, SEEDS)[:len(sl)].reshape(-1)
        q = res.js_solution.position.detach().cpu().numpy().reshape(BATCH, SEEDS, -1)[:len(sl), :, :6].astype(float)
        q = q.reshape(-1, 6)
        links = C.fk(q)
        pos, rot = C.pose_error(links[:, 5], np.repeat(Ts[sl], SEEDS, axis=0))
        good = (ok & (pos < FK_TOL_MM) & (rot < FK_TOL_DEG) & (q >= C.JOINT_LO - 1e-5).all(1)
                & (q <= C.JOINT_HI + 1e-5).all(1) & C.inside_walls(links))
        qd = np.degrees(q)
        noflip = good & (np.abs(qd[:, 3]) <= flip_deg) & (np.abs(qd[:, 5]) <= flip_deg)
        n_ik[sl] = good.reshape(len(sl), SEEDS).sum(1)
        n_ok[sl] = noflip.reshape(len(sl), SEEDS).sum(1)
        score = np.where(noflip, np.abs(qd[:, 3]) + np.abs(qd[:, 5]), np.inf).reshape(len(sl), SEEDS)
        best = score.argmin(1)
        has = np.isfinite(score.min(1))
        rep[sl[has]] = qd.reshape(len(sl), SEEDS, 6)[np.arange(len(sl))[has], best[has]]
    return n_ik, n_ok, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", default="x+")
    ap.add_argument("--roll", type=int, default=0, choices=C.ROLLS)
    ap.add_argument("--flip", type=float, default=90.0, help="|J4| 또는 |J6| 가 이보다 크면 뒤집힌 해로 보고 버린다 [deg]")
    ap.add_argument("--offsets", type=int, nargs=3, default=(50, 700, 25))
    ap.add_argument("--out", default=str(C.HERE))
    a = ap.parse_args()
    offsets = list(range(a.offsets[0], a.offsets[1] + 1, a.offsets[2]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ny, nh = len(C.YS), len(C.HS)
    inset = (np.abs(C.YS) <= C.Y_HALF - 40)[:, None] & ((C.HS >= 40) & (C.HS <= C.ZONE_H - 40))[None, :]

    print(f"공구 {a.tool}, roll {a.roll}° 고정 (플랜지 x 축이 {'위' if a.roll == 0 else str(a.roll) + '° 돌아감'}), "
          f"뒤집힌 해 기준 |J4| 또는 |J6| > {a.flip:g}°")
    print("비율은 벽에서 40 mm 안쪽 칸 (%d 칸) 기준, 벽 검사 포함\n" % inset.sum())
    print(" offset | IK 풀림 | 뒤집힘 제외 | 뒤집힘 제외 해의 관절 범위 (deg)")
    ik_all = np.zeros((len(offsets), ny, nh), int)
    ok_all = np.zeros_like(ik_all)
    rep_all = np.full((len(offsets), ny, nh, 6), np.nan)
    for io, off in enumerate(offsets):
        Ts, idx = goals(a.tool, off, a.roll)
        n_ik, n_ok, rep = solve(Ts, a.flip)
        ik_all[io][tuple(idx.T)], ok_all[io][tuple(idx.T)], rep_all[io][tuple(idx.T)] = n_ik, n_ok, rep
        R = rep_all[io][inset & (ok_all[io] > 0)]
        rng = " ".join(f"J{j + 1} {R[:, j].min():+4.0f}~{R[:, j].max():+4.0f}" for j in range(6)) if len(R) else "-"
        print(f" {off:+5d}  | {100 * (ik_all[io] > 0)[inset].mean():5.1f}% | {100 * (ok_all[io] > 0)[inset].mean():5.1f}%     | {rng}")

    print("\n높이별 — 뒤집힘 제외하고 줄 전체 (40 mm 안쪽 y 전부) 가 되는 offset")
    for ih in range(nh - 1, -1, -1):
        if not inset[:, ih].any():
            continue
        row = (ok_all[:, :, ih] > 0)[:, inset[:, ih]]
        full = [offsets[io] for io in range(len(offsets)) if row[io].all()]
        print(f"  h={C.HS[ih]:3d} | " + (f"{full[0]:+d} ~ {full[-1]:+d}" if full else "없음"))
    best = int(((ok_all > 0) & inset).sum((1, 2)).argmax())
    union = np.zeros((ny, nh), bool)
    for io in range(len(offsets)):
        union |= ok_all[io] > 0
    print(f"\n가장 좋은 offset {offsets[best]:+d} ({100 * (ok_all[best] > 0)[inset].mean():.1f}%), "
          f"어느 offset 으로도 안 되는 칸 {(inset & ~union).sum()} 개")
    np.savez(C.HERE / f"face_reach_roll{a.roll}.npz", offsets=offsets, ik=ik_all, ok=ok_all, q=rep_all, ys=C.YS, hs=C.HS)

    Y, H = np.meshgrid(C.YS, C.HS, indexing="ij")
    for io, off in enumerate(offsets):
        if not (ik_all[io] > 0).any():
            continue
        ik, ok = ik_all[io] > 0, ok_all[io] > 0
        fig, ax = plt.subplots(figsize=(7.5, 8))
        ax.scatter(Y[~ik], H[~ik], s=6, c="#d9d9d9", label="not reachable")
        ax.scatter(Y[ik & ~ok], H[ik & ~ok], s=22, c="#fdae6b", label="only with flipped wrist (|J4| or |J6| > %g°)" % a.flip)
        ax.scatter(Y[ok], H[ok], s=22, c="#08519c", label="reachable, wrist not flipped")
        ax.add_patch(plt.Rectangle((-C.Y_HALF, 0), 2 * C.Y_HALF, C.ZONE_H, fill=False, lw=1.5, color="k"))
        ax.add_patch(plt.Rectangle((-C.Y_HALF + 40, 40), 2 * (C.Y_HALF - 40), C.ZONE_H - 80, fill=False, lw=1, ls="--", color="k"))
        x0 = C.BASE_X0 + C.RAIL_MM[0] + off
        ax.set_title(f"rail offset {off:+d} mm  (tool {a.tool}, roll {a.roll}° fixed)\n"
                     f"reachable w/o flipped wrist: {100 * ok[inset].mean():.0f}% of cells inset 40 mm   |   "
                     f"contact plane world X {max(x0, C.ZONE_X[0])} ~ {min(C.BASE_X0 + C.RAIL_MM[1] + off, C.ZONE_X[1])}", fontsize=10)
        ax.set_xlabel("base y [mm]  (left = world +y wall)")
        ax.set_ylabel("height above floor [mm]")
        ax.set_xlim(-C.Y_HALF - 30, C.Y_HALF + 30)
        ax.set_ylim(-30, C.ZONE_H + 30)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"face_{a.tool}_roll{a.roll}_offset_{off:+04d}.png", dpi=110)
        plt.close(fig)
    print(f"그림: {out}/face_{a.tool}_roll{a.roll}_offset_*.png")


if __name__ == "__main__":
    main()
