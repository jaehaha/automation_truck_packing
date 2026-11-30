"""체커보드로 카메라 내부 파라미터(K, 왜곡)를 구해 camera_config.json 의 roles.<role> 에 저장한다.

  python modules/camera/tools/calibrate_intrinsics.py --role wrist --device 4 --cols 9 --rows 6 --square-mm 25

--cols/--rows 는 안쪽 코너 개수 (칸 수 - 1). 보드를 여러 위치·기울기로 보여 주며
  space = 보드가 잡힌 프레임 추가 (초록 코너가 보일 때), c = 보정 후 저장 (15장 이상 권장), q/ESC = 취소.
GUI 미리보기와 같은 해상도로 찍어야 한다 (기본은 장치 기본 해상도; GUI 도 기본 해상도를 쓴다).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

CAM_DIR = Path(__file__).resolve().parent.parent  # modules/camera
sys.path.insert(0, str(CAM_DIR))

from preview import save_role  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", required=True, choices=["wrist", "overview"])
    ap.add_argument("--device", required=True, help="카메라 번호 (/dev/videoN 의 N) 또는 경로")
    ap.add_argument("--cols", type=int, default=9, help="가로 안쪽 코너 수")
    ap.add_argument("--rows", type=int, default=6, help="세로 안쪽 코너 수")
    ap.add_argument("--square-mm", type=float, required=True, help="칸 한 변 [mm]")
    ap.add_argument("--min-views", type=int, default=10)
    args = ap.parse_args()

    src = f"/dev/video{args.device}" if args.device.isdigit() and sys.platform.startswith("linux") else args.device
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if isinstance(src, str) and src.startswith("/dev/") else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"{src} 를 열 수 없다.")
    pattern = (args.cols, args.rows)
    obj = np.zeros((args.cols * args.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm / 1000
    obj_pts, img_pts, size = [], [], None
    win = f"calibrate {args.role} (space: add, c: calibrate, q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = gray.shape[::-1]
            found, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK)
            view = img.copy()
            if found:
                cv2.drawChessboardCorners(view, pattern, corners, found)
            cv2.putText(view, f"views: {len(obj_pts)}  {size[0]}x{size[1]}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("취소")
                return
            if key == ord(" ") and found:
                obj_pts.append(obj)
                img_pts.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))
                print(f"추가: {len(obj_pts)}장")
            if key == ord("c"):
                if len(obj_pts) < args.min_views:
                    print(f"{len(obj_pts)}장 — 최소 {args.min_views}장 필요")
                    continue
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    print(f"재투영 RMS = {rms:.3f} px (1 px 이하면 양호)\nK =\n{np.round(K, 1)}\ndist = {np.round(dist.ravel(), 4)}")
    save_role(args.role, {"K": K.tolist(), "dist": dist.ravel().tolist(), "image_size": list(size)})
    print(f"-> {CAM_DIR / 'camera_config.json'} roles.{args.role}")


if __name__ == "__main__":
    main()
