"""face_reach_<tool>.npz → offset 마다 그림 하나: y-z 면 위에서 IK 가 풀린 칸을 점으로 찍는다.

    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/fixed_rail/plot_points.py [--tool x+] [--out DIR]

점 색 = 되는 roll 수 (1 ~ 4), 회색 작은 점 = 안 풀림. 벽 검사 (팔꿈치·손목·플랜지가 벽 안쪽) 포함.
점선 = 벽에서 40 mm 안쪽 (든 상자 중심이 올 수 있는 범위). 그림 x 축은 베이스 y (= 월드 −y), y 축은 바닥판 위 높이.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import common as C  # noqa: E402

COLORS = {1: "#9ecae1", 2: "#4292c6", 3: "#08519c", 4: "#e6550d"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", default="x+")
    ap.add_argument("--out", default=str(C.HERE))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(C.HERE / f"face_reach_{a.tool}.npz")
    offsets, env, ys, hs = d["offsets"], d["env"], d["ys"], d["hs"]
    Y, H = np.meshgrid(ys, hs, indexing="ij")
    inset = (np.abs(ys) <= C.Y_HALF - 40)[:, None] & ((hs >= 40) & (hs <= C.ZONE_H - 40))[None, :]

    for off, e in zip(offsets, env):
        n = (e > 0).sum(-1)                       # [ny, nh] 되는 roll 수
        fig, ax = plt.subplots(figsize=(7.5, 8))
        ax.scatter(Y[n == 0], H[n == 0], s=6, c="#d9d9d9", label="not reachable")
        for k in (1, 2, 3, 4):
            m = n == k
            if m.any():
                ax.scatter(Y[m], H[m], s=22, c=COLORS[k], label=f"{k} of 4 rolls")
        ax.add_patch(plt.Rectangle((-C.Y_HALF, 0), 2 * C.Y_HALF, C.ZONE_H, fill=False, lw=1.5, color="k"))
        ax.add_patch(plt.Rectangle((-C.Y_HALF + 40, 40), 2 * (C.Y_HALF - 40), C.ZONE_H - 80,
                                   fill=False, lw=1, ls="--", color="k"))
        pct_all = 100 * (n > 0)[inset].mean()
        x0, x1 = C.BASE_X0 + C.RAIL_MM[0] + int(off), min(C.BASE_X0 + C.RAIL_MM[1] + int(off), C.ZONE_X[1])
        ax.set_title(f"rail offset {int(off):+d} mm  (tool {a.tool})\n"
                     f"reachable: {pct_all:.0f}% of cells inset 40 mm   |   contact plane world X {max(x0, C.ZONE_X[0])} ~ {x1}")
        ax.set_xlabel("base y [mm]  (left = world +y wall)")
        ax.set_ylabel("height above floor [mm]")
        ax.set_xlim(-C.Y_HALF - 30, C.Y_HALF + 30)
        ax.set_ylim(-30, C.ZONE_H + 30)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5, fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"face_{a.tool}_offset_{int(off):+04d}.png", dpi=110)
        plt.close(fig)
    print(f"저장: {out} ({len(offsets)} 장)")


if __name__ == "__main__":
    main()
