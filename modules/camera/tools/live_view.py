"""D435 컬러 화면을 창으로 띄우고, 인식된 ArUco 마커를 표시한다.

  python modules/camera/tools/live_view.py

마커마다 ID, 크기(mm), 화면상 짧은 변(px), 거리(m), 내려다보는 각도를 적고,
마커 좌표축(x 빨강, y 초록, z 파랑)을 그린다.
키: q 또는 ESC = 종료, s = 현재 프레임을 modules/camera/results/ 에 저장.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

import sys
from pathlib import Path

CAM_DIR = Path(__file__).resolve().parent.parent  # modules/camera
sys.path.insert(0, str(CAM_DIR))

import aruco_utils as au
from realsense_io import D435

WINDOW = "D435 color (q: quit, s: save)"


def main() -> None:
    detector = au.make_detector()
    with D435() as cam:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)
        for frame in cam.frames():
            raw = frame.color
            view = raw.copy()
            found = au.detect(detector, raw)
            for mid, corners in sorted(found.items()):
                cv2.polylines(view, [corners.astype(np.int32)], True, (0, 255, 0), 3)
                label = f"ID{mid} {au.side_px(corners)[0]:.0f}px"
                mm = au.SHEET_SIZES_MM.get(mid)
                if mm:
                    pose = au.estimate_pose(corners, mm / 1000, cam.K, cam.dist)
                    # 마커 좌표축: x 빨강, y 초록, z 파랑(윗면 법선). 축 길이 = 마커 한 변.
                    cv2.drawFrameAxes(view, cam.K, cam.dist, cv2.Rodrigues(pose.R)[0], pose.t, mm / 1000, 4)
                    r = float(np.linalg.norm(pose.t))
                    ang = math.degrees(math.asin(abs(pose.R[:, 2] @ pose.t) / r))
                    label = f"ID{mid} {mm}mm {au.side_px(corners)[0]:.0f}px {r:.2f}m {ang:.0f}deg"
                org = tuple(int(v) for v in corners.min(0) - (0, 12))
                cv2.putText(view, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
                cv2.putText(view, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            status = f"detected: {sorted(found)}" if found else "no marker"
            cv2.putText(view, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(view, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            try:
                closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:  # 창을 X 버튼으로 닫으면 Qt 백엔드는 예외를 낸다
                closed = True
            if key in (ord("q"), 27) or closed:
                break
            if key == ord("s"):
                path = CAM_DIR / "results" / f"live_{time.strftime('%H%M%S')}.png"
                path.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(path), raw)
                print(f"저장: {path}", flush=True)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
