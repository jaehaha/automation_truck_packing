"""실물 테스트 시트(aruco_5x5_test_A4.pdf) 인식 테스트. sim 표와 같은 항목을 기록한다.

시트를 상자 윗면 높이에 평평하게 놓고, 카메라 배치(높이·거리)를 바꿔 가며 실행한다.
ID 별 인식률, 화면상 픽셀 크기, 카메라까지의 거리, 내려다보는 각도를 출력하고 CSV 에 누적한다.

  python modules/camera/tools/real_sheet_test.py --label H0.7_D1.0            # D435 에서 60 프레임
  python modules/camera/tools/real_sheet_test.py --label test --image a.png   # 저장된 1080p 이미지로 (fx 추정값 사용)
"""
from __future__ import annotations

import argparse
import csv
import math

import cv2
import numpy as np

import sys
from pathlib import Path

CAM_DIR = Path(__file__).resolve().parent.parent  # modules/camera
sys.path.insert(0, str(CAM_DIR))

import aruco_utils as au


def analyse(frames: list[np.ndarray], K: np.ndarray, dist: np.ndarray | None, label: str) -> list[dict]:
    detector = au.make_detector()
    per_id = {i: dict(hits=0, px_min=[], px_mean=[], rng=[], ang=[]) for i in au.SHEET_SIZES_MM}
    for img in frames:
        for mid, corners in au.detect(detector, img).items():
            if mid not in per_id:
                continue
            s = per_id[mid]
            s["hits"] += 1
            mn, mean = au.side_px(corners)
            s["px_min"].append(mn)
            s["px_mean"].append(mean)
            pose = au.estimate_pose(corners, au.SHEET_SIZES_MM[mid] / 1000, K, dist)
            if pose is not None:
                r = np.linalg.norm(pose.t)
                s["rng"].append(r)
                # 시선과 마커 평면이 이루는 각 = sim 의 '내려다보는 각도'
                s["ang"].append(math.degrees(math.asin(abs(pose.R[:, 2] @ pose.t) / r)))

    # 인식 못 한 마커도 같은 시트 위에 있으므로, 인식된 마커들의 거리·각도로 기대 픽셀 크기를 계산한다.
    all_rng = [np.median(s["rng"]) for s in per_id.values() if s["rng"]]
    all_ang = [np.median(s["ang"]) for s in per_id.values() if s["ang"]]
    sheet_rng = float(np.median(all_rng)) if all_rng else float("nan")
    sheet_ang = float(np.median(all_ang)) if all_ang else float("nan")
    med = lambda v: round(float(np.median(v)), 1) if v else float("nan")
    rows = []
    for mid, mm in au.SHEET_SIZES_MM.items():
        s = per_id[mid]
        rng = float(np.median(s["rng"])) if s["rng"] else sheet_rng
        ang = float(np.median(s["ang"])) if s["ang"] else sheet_ang
        rows.append(dict(
            label=label, marker_id=mid, marker_mm=mm, frames=len(frames),
            detect_rate=round(s["hits"] / len(frames), 3),
            slant_dist_m=round(rng, 3), look_down_deg=round(ang, 1),
            px_expected_short=round(K[0, 0] * mm / 1000 / rng * math.sin(math.radians(ang)), 1),
            px_measured_min=med(s["px_min"]), px_measured_mean=med(s["px_mean"]),
        ))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="이 배치의 이름 (예: H0.7_D1.0)")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--image", nargs="+", help="카메라 대신 쓸 이미지 파일")
    ap.add_argument("--fx", type=float, default=1400.0, help="--image 사용 시 초점거리 추정값 [px]")
    ap.add_argument("--out", type=Path, default=CAM_DIR / "results" / "real_sheet.csv")
    ap.add_argument("--save-frame", action="store_true", help="마지막 프레임을 결과 폴더에 저장")
    args = ap.parse_args()

    if args.image:
        frames = [cv2.imread(p) for p in args.image]
        if any(f is None for f in frames):
            raise SystemExit("읽을 수 없는 이미지가 있다.")
        h, w = frames[0].shape[:2]
        K = np.array([[args.fx, 0, w / 2], [0, args.fx, h / 2], [0, 0, 1]], dtype=np.float64)
        dist = None
    else:
        from realsense_io import D435

        with D435() as cam:
            frames = [f.color for f in cam.frames(args.frames)]
            K, dist = cam.K, cam.dist
        print(f"intrinsics: fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} dist={np.round(dist, 4)}")

    rows = analyse(frames, K, dist, args.label)
    print(f"{'ID':>2} {'mm':>3} {'인식률':>5} {'거리m':>6} {'각도':>5} {'기대px':>6} {'측정px':>6}")
    for r in rows:
        print(f"{r['marker_id']:>2} {r['marker_mm']:>3} {r['detect_rate']*100:>6.0f}% {r['slant_dist_m']:>6.2f} "
              f"{r['look_down_deg']:>5.0f}° {r['px_expected_short']:>6.0f} {r['px_measured_min']:>6.0f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new = not args.out.exists()
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    if args.save_frame:
        cv2.imwrite(str(args.out.parent / f"real_{args.label}.png"), frames[-1])
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
