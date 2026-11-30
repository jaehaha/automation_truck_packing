"""MuJoCo sim(sim_with_dc)의 가벽 위 카메라로 상자 윗면 ArUco 마커가 잡히는지 확인한다.

모델의 카메라 "rgb"(D435 컬러, 1920x1080, 수평 69도)로 렌더링하고, 실물과 같은 검출 코드로 인식한다.
80x80x100mm 상자(윗면이 가장 작은 종류)를 바닥판(z=0.04) 위 여러 위치에 놓고 마커 크기별로 본다.

  python modules/camera/sim/sim_mujoco_marker_test.py                    # 표 -> results/mujoco_marker_test.md
  python modules/camera/sim/sim_mujoco_marker_test.py --layers 1 2 3     # 상자를 2, 3단으로 쌓은 높이도
  python modules/camera/sim/sim_mujoco_marker_test.py --hide-arm         # 팔 가림 없이 기하만 볼 때
"""
from __future__ import annotations

import argparse
import csv
import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

import sys
from pathlib import Path

CAM_DIR = Path(__file__).resolve().parent.parent  # modules/camera
sys.path.insert(0, str(CAM_DIR))

import aruco_utils as au
from sim_marker_sweep import CONDITIONS, top_face_texture

SIM_MODEL = Path("/home/pipeboy/Desktop/sangbu/sim_with_dc/model/manibox_modified.xml")
CAMERA = "rgb"
SS = 2  # 슈퍼샘플 배율 (비스듬한 면의 텍스처가 밉맵으로 뭉개지는 것을 줄인다)
DECK = 0.04  # 바닥판 윗면 z [m]
BOX = (0.08, 0.08, 0.10)  # 상자 L x W x H [m]
BOX_XS = (0.125, 0.24, 0.44, 0.64, 0.84)  # 상자 중심 x. 0.125 = 투입 위치(도면 x=85mm + 프레임 40mm)
BOX_YS = (0.12, 0.28, 0.44)
YAWS_DEG = (0.0, 30.0)
BOX_RGBA = (0.12, 0.25, 0.60, 1.0)  # 파랑 시트지 (어두운 색 = 불리한 쪽)


def build(marker_id: int, size_mm: float, layer: int, yaw_deg: float, hide_arm: bool, tex_dir: Path):
    """상자 15개(윗면에 같은 마커)를 얹은 모델을 만든다."""
    spec = mujoco.MjSpec.from_file(str(SIM_MODEL))
    spec.visual.global_.offwidth = 1920 * SS
    spec.visual.global_.offheight = 1080 * SS
    cond = CONDITIONS["nominal"]
    tex = top_face_texture(marker_id, size_mm, BOX[0] * 1000, cond)
    tex[(tex == np.array(cond["box"], np.uint8)).all(-1)] = [int(c * 255) for c in BOX_RGBA[2::-1]]
    tex_path = (tex_dir / f"top_{marker_id}.png").resolve()  # MuJoCo 는 상대 경로를 모델 폴더 기준으로 찾는다
    cv2.imwrite(str(tex_path), tex)
    spec.add_texture(name="top", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(tex_path))
    mat = spec.add_material(name="top")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "top"

    top_z = DECK + layer * BOX[2]
    yaw = math.radians(yaw_deg)
    quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    centers = []
    for x in BOX_XS:
        for y in BOX_YS:
            h = top_z - DECK
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, y, DECK + h / 2], quat=quat,
                                    size=[BOX[0] / 2, BOX[1] / 2, h / 2], rgba=list(BOX_RGBA),
                                    contype=0, conaffinity=0)
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, y, top_z + 0.0003], quat=quat,
                                    size=[BOX[0] / 2, BOX[1] / 2, 0.0003], material="top",
                                    contype=0, conaffinity=0)
            centers.append((x, y, top_z))
    model = spec.compile()
    if hide_arm:
        for g in range(model.ngeom):
            body = model.body(model.geom_bodyid[g]).name
            if body.startswith(("link", "piper")):
                model.geom_rgba[g, 3] = 0.0
    return model, np.array(centers)


def render(model: mujoco.MjModel, rail: float, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(BGR 1080p, K, R_cam_world, cam_pos). 카메라 좌표계는 OpenCV 규약(z 전방, y 아래)."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key))
    data.qpos[model.joint("rail").qposadr[0]] = rail
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 1080 * SS, 1920 * SS) as r:
        r.update_scene(data, camera=CAMERA)
        rgb = r.render()
    img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (1920, 1080), interpolation=cv2.INTER_AREA)
    cam = model.camera(CAMERA)
    f = 1080 / (2 * math.tan(math.radians(float(cam.fovy[0])) / 2))
    K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]])
    R_wc = data.cam_xmat[cam.id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])  # MuJoCo(-z 전방) -> OpenCV
    return img, K, R_wc.T, data.cam_xpos[cam.id].copy()


def degrade(img: np.ndarray, cond: dict, rng: np.random.Generator) -> np.ndarray:
    """렌즈 흐림, 낮은 대비, 센서 노이즈."""
    lo, hi = cond["black"], cond["white"]
    out = cv2.GaussianBlur(img, (0, 0), cond["blur_sigma"]).astype(np.float32)
    out = lo + out * (hi - lo) / 255.0
    return np.clip(out + rng.normal(0, cond["noise_sigma"], out.shape), 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[70, 60, 50, 45, 40, 35, 30], help="마커 크기 [mm]")
    ap.add_argument("--layers", type=int, nargs="+", default=[1], help="상자 단수 (윗면 높이 = 단수 x 100mm)")
    ap.add_argument("--rail", type=float, default=0.40, help="팔을 세워 둘 레일 위치 [m]")
    ap.add_argument("--key", default="home", help="팔 자세 키프레임")
    ap.add_argument("--hide-arm", action="store_true")
    ap.add_argument("--noise-trials", type=int, default=5)
    ap.add_argument("--out", type=Path, default=CAM_DIR / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    size_to_id = {mm: i for i, mm in au.SHEET_SIZES_MM.items()}
    detector = au.make_detector()
    rng = np.random.default_rng(0)

    rows = []
    for layer in args.layers:
        for mm in args.sizes:
            mid = size_to_id[mm]
            for yaw in YAWS_DEG:
                model, centers = build(mid, mm, layer, yaw, args.hide_arm, args.out)
                img, K, R_cw, cam_pos = render(model, args.rail, args.key)
                if mm == 50 and yaw == 0:
                    cv2.imwrite(str(args.out / f"mujoco_rgb_layer{layer}_50mm.png"), img)
                uv = (centers - cam_pos) @ R_cw.T
                uv = uv[:, :2] / uv[:, 2:3] * K[0, 0] + K[:2, 2]
                for cname, cond in CONDITIONS.items():
                    hits = np.zeros(len(centers))
                    px = [[] for _ in centers]
                    for _ in range(args.noise_trials):
                        frame = degrade(img, cond, rng)
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        corners, ids, _ = detector.detectMarkers(gray)
                        for c, i in zip(corners, [] if ids is None else ids.flatten()):
                            if int(i) != mid:
                                continue
                            c = c.reshape(4, 2)
                            k = int(np.argmin(np.linalg.norm(uv - c.mean(0), axis=1)))
                            if np.linalg.norm(uv[k] - c.mean(0)) < 15:
                                hits[k] += 1
                                px[k].append(au.side_px(c)[0])
                    for k, (x, y, z) in enumerate(centers):
                        d = np.array([x, y, z]) - cam_pos
                        rows.append(dict(
                            layer=layer, marker_mm=mm, yaw_deg=yaw, condition=cname, box_x=x, box_y=y, top_z=round(z, 3),
                            horiz_dist_m=round(float(np.hypot(d[0], d[1])), 3),
                            slant_dist_m=round(float(np.linalg.norm(d)), 3),
                            look_down_deg=round(math.degrees(math.atan2(-d[2], np.hypot(d[0], d[1]))), 1),
                            in_view=bool(0 <= uv[k, 0] < 1920 and 0 <= uv[k, 1] < 1080),
                            detect_rate=hits[k] / args.noise_trials,
                            px_measured_min=round(float(np.median(px[k])), 1) if px[k] else float("nan"),
                        ))
    for p in args.out.glob("top_*.png"):
        p.unlink()

    with open(args.out / "mujoco_marker_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 표: 행 = 마커 크기, 열 = 상자 x 위치. 셀 = 인식된 (y, yaw, 노이즈) 조합의 비율.
    out = ["# MuJoCo sim 마커 인식 (가벽 위 카메라)", "",
           f"- 카메라 `{CAMERA}`: 1920x1080. 상자 80x80x100mm, 파랑 윗면, 바닥판 z={DECK}.",
           f"- 팔: 키프레임 `{args.key}`, rail={args.rail}" + (" (숨김)" if args.hide_arm else "") + ".",
           f"- 각 칸은 y 위치 {len(BOX_YS)}곳 x yaw {len(YAWS_DEG)}가지 x 노이즈 {args.noise_trials}회의 평균 인식률, `nominal / harsh`.",
           "- 괄호는 카메라에서의 수평 거리와 내려다보는 각도(y=0.28 기준).", ""]
    for layer in args.layers:
        sub = [r for r in rows if r["layer"] == layer]
        out += [f"## {layer}단 (윗면 z = {DECK + layer * BOX[2]:.2f} m)", ""]
        head = []
        for x in BOX_XS:
            r = next(r for r in sub if r["box_x"] == x and r["box_y"] == 0.28)
            head.append(f"x={x:.3f} ({r['horiz_dist_m']:.2f}m, {r['look_down_deg']:.0f}°)")
        out += ["| 마커 | " + " | ".join(head) + " |", "|---|" + "---|" * len(BOX_XS)]
        for mm in args.sizes:
            cells = []
            for x in BOX_XS:
                cell = []
                for cname in CONDITIONS:
                    sel = [r for r in sub if r["marker_mm"] == mm and r["box_x"] == x and r["condition"] == cname]
                    if not any(r["in_view"] for r in sel):
                        cell.append("화면 밖")
                    else:
                        cell.append(f"{np.mean([r['detect_rate'] for r in sel]) * 100:.0f}%")
                pxs = [r["px_measured_min"] for r in sub if r["marker_mm"] == mm and r["box_x"] == x
                       and not math.isnan(r["px_measured_min"])]
                cells.append(" / ".join(cell) + (f" ({np.median(pxs):.0f}px)" if pxs else ""))
            out.append(f"| {mm}mm | " + " | ".join(cells) + " |")
        out.append("")
    (args.out / "mujoco_marker_test.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
