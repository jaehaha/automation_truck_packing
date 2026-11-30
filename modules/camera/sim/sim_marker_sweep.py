"""합성 렌더링 sim: 카메라 배치별·마커 크기별 인식률과 화면상 픽셀 크기 표를 만든다.

D435 RGB(1920x1080) 핀홀 모델로 상자 윗면(마커 + 흰 여백 + 컬러 시트지)을 렌더링하고
실물과 같은 검출 코드(aruco_utils)로 인식한다.

인식 여부는 카메라 설치 각도 자체가 아니라 아래 두 값으로 결정된다(각도는 화면 안 위치만 바꾼다).
  H: 카메라 렌즈가 상자 윗면보다 얼마나 높은가 [m]   (상자가 쌓이면 H 가 줄어든다)
  D: 카메라에서 상자까지의 수평 거리 [m]
내려다보는 각도 = atan(H / D).

실행:
  python modules/camera/sim/sim_marker_sweep.py                  # 기본 스윕 -> modules/camera/results/
  python modules/camera/sim/sim_marker_sweep.py --heights 0.6 0.8 --dists 0.4 0.8 1.2 --fx 1380
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import zlib
from multiprocessing import Pool

import cv2
import numpy as np

import sys
from pathlib import Path

CAM_DIR = Path(__file__).resolve().parent.parent  # modules/camera
sys.path.insert(0, str(CAM_DIR))

import aruco_utils as au

W, H_IMG = 1920, 1080
SS = 4  # 안티에일리어싱용 슈퍼샘플 배율
TEX_PX_PER_MM = 4

# 화질 조건. 'nominal' 은 깨끗한 D435 RGB, 'harsh' 는 초점 흐림·노이즈·낮은 대비를 가정한 보수적 조건.
CONDITIONS = {
    "nominal": dict(blur_sigma=0.8, noise_sigma=3.0, black=40, white=215, box=(140, 60, 30), bg=110),
    "harsh": dict(blur_sigma=1.5, noise_sigma=7.0, black=60, white=190, box=(110, 50, 30), bg=60),
}


def camera_matrix(fx: float) -> np.ndarray:
    return np.array([[fx, 0, W / 2], [0, fx, H_IMG / 2], [0, 0, 1]], dtype=np.float64)


def look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """R_cam_world. 카메라 좌표계: z 전방, x 오른쪽, y 아래. 월드: z 위."""
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def top_face_texture(marker_id: int, size_mm: float, top_mm: float, cond: dict) -> np.ndarray:
    """상자 윗면 텍스처(BGR). 마커 주위 흰 여백은 한 칸(크기/7), 윗면을 넘으면 잘린다."""
    n = int(round(top_mm * TEX_PX_PER_MM))
    tex = np.empty((n, n, 3), np.uint8)
    tex[:] = cond["box"]
    m = int(round(size_mm * TEX_PX_PER_MM))
    quiet = int(round(size_mm / 7 * TEX_PX_PER_MM))
    marker = cv2.aruco.generateImageMarker(au.DICTIONARY, marker_id, m)
    marker = np.where(marker > 127, cond["white"], cond["black"]).astype(np.uint8)
    c = n // 2
    w0, w1 = max(0, c - m // 2 - quiet), min(n, c - m // 2 + m + quiet)
    tex[w0:w1, w0:w1] = cond["white"]
    o = c - m // 2
    tex[o : o + m, o : o + m] = marker[..., None]
    return tex


def render(
    tex: np.ndarray, top_mm: float, K: np.ndarray, R_cw: np.ndarray, cam_pos: np.ndarray,
    center: np.ndarray, yaw: float, cond: dict, rng: np.random.Generator,
) -> np.ndarray | None:
    """윗면 텍스처를 1080p 프레임에 투영한다. 윗면이 화면을 벗어나면 None."""
    half = top_mm / 2000.0
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy], [sy, cy]])
    # 텍스처 네 귀퉁이(TL, TR, BR, BL) -> 월드 -> 이미지
    local = np.array([[-half, half], [half, half], [half, -half], [-half, -half]])
    world = np.c_[local @ Rz.T + center[:2], np.full(4, center[2])]
    cam = (world - cam_pos) @ R_cw.T
    if (cam[:, 2] <= 0.05).any():
        return None
    uv = cam[:, :2] / cam[:, 2:3] * K[0, 0] + K[:2, 2]
    if (uv < 2).any() or (uv[:, 0] > W - 3).any() or (uv[:, 1] > H_IMG - 3).any():
        return None

    x0, y0 = np.floor(uv.min(0)).astype(int) - 2
    x1, y1 = np.ceil(uv.max(0)).astype(int) + 3
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H_IMG)
    n = tex.shape[0]
    src = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32) - 0.5
    # 픽셀 중심 규약: 슈퍼샘플 인덱스 k 는 최종 픽셀 좌표 (k + 0.5) / SS - 0.5 에 해당한다.
    dst = ((uv - [x0, y0] + 0.5) * SS - 0.5).astype(np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    size = ((x1 - x0) * SS, (y1 - y0) * SS)
    patch = cv2.warpPerspective(tex, Hm, size, flags=cv2.INTER_LINEAR, borderValue=(cond["bg"],) * 3)
    mask = cv2.warpPerspective(np.full((n, n), 255, np.uint8), Hm, size, flags=cv2.INTER_LINEAR)
    patch[mask < 128] = cond["bg"]
    patch = cv2.resize(patch, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)

    img = np.full((H_IMG, W, 3), cond["bg"], np.uint8)
    img[y0:y1, x0:x1] = patch
    img = cv2.GaussianBlur(img, (0, 0), cond["blur_sigma"])
    noise = rng.normal(0, cond["noise_sigma"], img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def run_cell(args: tuple) -> dict:
    cond_name, h, d, marker_id, size_mm, top_mm, fx, trials = args
    cv2.setNumThreads(1)  # 프로세스 풀과 OpenCV 내부 스레드가 겹치지 않게 한다
    cond = CONDITIONS[cond_name]
    K = camera_matrix(fx)
    rng = np.random.default_rng(zlib.crc32(repr(args).encode()))
    detector = au.make_detector()
    tex = top_face_texture(marker_id, size_mm, top_mm, cond)
    cam_pos = np.array([0.0, 0.0, h])
    slant = math.hypot(h, d)

    hits, px_min, px_mean, pos_err, lat_err = 0, [], [], [], []
    done = 0
    while done < trials:
        center = np.array([d, 0.0, 0.0])
        # 카메라는 상자를 정조준하지 않는다: 조준점을 흩어서 마커가 화면 여러 위치에 오게 한다.
        aim = center + rng.uniform(-0.3, 0.3, 3) * slant * [1, 1, 0]
        R_cw = look_at(cam_pos, aim)
        yaw = rng.uniform(0, 2 * math.pi)
        img = render(tex, top_mm, K, R_cw, cam_pos, center, yaw, cond, rng)
        if img is None:
            continue
        done += 1
        corners = au.detect(detector, img).get(marker_id)
        if corners is None:
            continue
        hits += 1
        mn, mean = au.side_px(corners)
        px_min.append(mn)
        px_mean.append(mean)
        pose = au.estimate_pose(corners, size_mm / 1000, K, up_in_cam=R_cw[:, 2])
        true_t = R_cw @ (center - cam_pos)
        e = pose.t - true_t
        ray = true_t / np.linalg.norm(true_t)
        pos_err.append(np.linalg.norm(e) * 1000)
        lat_err.append(np.linalg.norm(e - (e @ ray) * ray) * 1000)  # 시선에 수직인 성분

    # 인식 실패 시에도 화면상 크기를 알 수 있도록 기하학적 기댓값을 같이 기록한다.
    px_front = fx * size_mm / 1000 / slant  # 시선에 수직인 변
    px_fore = px_front * h / slant  # 시선 방향으로 눌린 변
    med = lambda v: float(np.median(v)) if v else float("nan")
    return dict(
        condition=cond_name, cam_height_m=h, horiz_dist_m=d, slant_dist_m=round(slant, 3),
        look_down_deg=round(math.degrees(math.atan2(h, d)), 1), marker_mm=size_mm,
        detect_rate=hits / trials, px_expected_long=round(px_front, 1), px_expected_short=round(px_fore, 1),
        px_measured_min=round(med(px_min), 1), px_measured_mean=round(med(px_mean), 1),
        pos_err_mm_median=round(med(pos_err), 2), pos_err_mm_max=round(max(pos_err), 2) if pos_err else float("nan"),
        lateral_err_mm_median=round(med(lat_err), 2),
    )


def write_markdown(rows: list[dict], path: Path, args: argparse.Namespace) -> None:
    key = lambda r: (r["condition"], r["cam_height_m"], r["horiz_dist_m"], r["marker_mm"])
    idx = {key(r): r for r in rows}
    sizes = sorted({r["marker_mm"] for r in rows}, reverse=True)
    out = [
        "# sim 마커 인식 스윕 결과",
        "",
        f"- 카메라: {W}x{H_IMG}, fx={args.fx:.0f}px (추정값), 왜곡 없음. 상자 윗면 {args.top_mm:.0f}x{args.top_mm:.0f}mm(가장 작은 상자).",
        f"- 셀마다 {args.trials}회 시도(상자 yaw·화면 내 위치 무작위).",
        "- H = 카메라가 상자 윗면보다 높은 정도, D = 수평 거리. 괄호는 내려다보는 각도.",
        "- 셀 표기: `짧은 변 px / nominal 인식률 / harsh 인식률`. 짧은 변 px 는 기하학적 기댓값(시선 방향으로 눌린 변).",
        "",
    ]
    for h in args.heights:
        out += [f"## H = {h:.2f} m", ""]
        out.append("| 마커 | " + " | ".join(
            f"D={d:.2f}m ({math.degrees(math.atan2(h, d)):.0f}°)" for d in args.dists) + " |")
        out.append("|---|" + "---|" * len(args.dists))
        for s in sizes:
            cells = []
            for d in args.dists:
                n, hs = idx[("nominal", h, d, s)], idx[("harsh", h, d, s)]
                cells.append(f"{n['px_expected_short']:.0f}px / {n['detect_rate']*100:.0f}% / {hs['detect_rate']*100:.0f}%")
            out.append(f"| {s:.0f}mm | " + " | ".join(cells) + " |")
        out.append("")

    out += ["## 배치별 최소 마커 크기", "",
            "두 조건 모두 인식률 95% 이상이고, 그보다 큰 크기도 모두 통과하는 가장 작은 크기 (`-` = 70mm 로도 부족).", "",
            "| H \\ D | " + " | ".join(f"{d:.2f}m" for d in args.dists) + " |",
            "|---|" + "---|" * len(args.dists)]
    for h in args.heights:
        cells = []
        for d in args.dists:
            ok = [s for s in sizes if all(idx[(c, h, d, s)]["detect_rate"] >= 0.95 for c in CONDITIONS)]
            # 더 큰 크기가 모두 통과하는 구간의 최솟값만 인정한다.
            best = None
            for s in sizes:
                if s in ok:
                    best = s
                else:
                    break
            cells.append(f"{best:.0f}mm" if best else "-")
        out.append(f"| {h:.2f}m | " + " | ".join(cells) + " |")

    out += ["", "## 위치 오차 (nominal, 중앙값 mm)", "",
            "RGB 만으로 구한 마커 중심 위치의 오차. 셀 표기: `전체 오차 / 시선에 수직인 성분`.",
            "전체 오차의 대부분은 시선 방향(거리) 오차다. 인식 실패 셀은 `-`.", ""]
    for h in args.heights:
        out += [f"### H = {h:.2f} m", "",
                "| 마커 | " + " | ".join(f"D={d:.2f}m" for d in args.dists) + " |",
                "|---|" + "---|" * len(args.dists)]
        for s in sizes:
            cells = []
            for d in args.dists:
                r = idx[("nominal", h, d, s)]
                v, lat = r["pos_err_mm_median"], r["lateral_err_mm_median"]
                cells.append("-" if math.isnan(v) else f"{v:.1f} / {lat:.1f}")
            out.append(f"| {s:.0f}mm | " + " | ".join(cells) + " |")
        out.append("")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heights", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9, 1.2],
                    help="카메라가 상자 윗면보다 높은 정도 H [m]")
    ap.add_argument("--dists", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
                    help="카메라~상자 수평 거리 D [m]")
    ap.add_argument("--fx", type=float, default=1400.0, help="1080p 기준 초점거리 [px]. 실제 intrinsics 로 바꿀 것")
    ap.add_argument("--top-mm", type=float, default=80.0, help="상자 윗면 한 변 [mm]")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--out", type=Path, default=CAM_DIR / "results")
    ap.add_argument("--save-examples", action="store_true", help="조건별 예시 프레임을 PNG 로 저장")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = [
        (c, h, d, mid, float(mm), args.top_mm, args.fx, args.trials)
        for c, h, d, (mid, mm) in itertools.product(CONDITIONS, args.heights, args.dists, au.SHEET_SIZES_MM.items())
    ]
    with Pool() as pool:
        rows = pool.map(run_cell, jobs, chunksize=4)

    with open(args.out / "sim_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_markdown(rows, args.out / "sim_sweep.md", args)
    print(f"{len(rows)}개 셀 완료 -> {args.out}/sim_sweep.csv, {args.out}/sim_sweep.md")

    if args.save_examples:
        K = camera_matrix(args.fx)
        for cname, cond in CONDITIONS.items():
            h, d, mm = args.heights[len(args.heights) // 2], args.dists[len(args.dists) // 2], 50.0
            cam = np.array([0, 0, h])
            center = np.array([d, 0, 0.0])
            img = render(top_face_texture(2, mm, args.top_mm, cond), args.top_mm, K, look_at(cam, center.copy()),
                         cam, center, 0.5, cond, np.random.default_rng(0))
            cv2.imwrite(str(args.out / f"example_{cname}_H{h}_D{d}_{mm:.0f}mm.png"), img)


if __name__ == "__main__":
    main()
