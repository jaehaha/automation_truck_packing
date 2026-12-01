"""ArUco 공통 유틸: 검출기, 화면상 크기 계산, 마커 pose 추정.

box_pose.py, camera.py, preview.py, calibration/calibrate.py 가 같은 코드를 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DICT_ID = cv2.aruco.DICT_5X5_50
DICTIONARY = cv2.aruco.getPredefinedDictionary(DICT_ID)


def make_detector(dictionary: cv2.aruco.Dictionary = DICTIONARY) -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def roi_px(roi, w: int, h: int) -> tuple[int, int, int, int] | None:
    """검사 영역 (x0, y0, x1, y1) — 프레임 비율 0~1 → 픽셀. None / 전체면 None."""
    if roi is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in roi)
    x0, x1 = sorted((max(0.0, x0), min(1.0, x1)))
    y0, y1 = sorted((max(0.0, y0), min(1.0, y1)))
    if x1 - x0 < 0.02 or y1 - y0 < 0.02 or (x0, y0, x1, y1) == (0.0, 0.0, 1.0, 1.0):
        return None
    return int(x0 * w), int(y0 * h), int(round(x1 * w)), int(round(y1 * h))


def detect(detector: cv2.aruco.ArucoDetector, image: np.ndarray, roi=None) -> dict[int, np.ndarray]:
    """{marker_id: corners(4,2)} 를 돌려준다. 코너 순서는 TL, TR, BR, BL.

    roi: 검사 영역 (x0, y0, x1, y1), 프레임 비율 0~1. 주면 그 안만 검사하고 코너는 전체 프레임 픽셀로 돌려준다.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    box = roi_px(roi, gray.shape[1], gray.shape[0])
    if box is not None:
        x0, y0, x1, y1 = box
        found = detect(detector, gray[y0:y1, x0:x1])
        return {mid: c + (x0, y0) for mid, c in found.items()}
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or not len(ids):
        # 가까이서 크고 흐리게 찍힌 마커는 검출기의 적응형 이진화로 테두리 사각형이 안 잡힌다 → 전역(Otsu) 이진화로 한 번 더
        corners, ids, _ = detector.detectMarkers(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    if ids is None or not len(ids):
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.flatten(), corners)}


def side_px(corners: np.ndarray) -> tuple[float, float]:
    """화면상 네 변 길이의 (최솟값, 평균). 비스듬히 볼 때는 최솟값이 인식 한계를 결정한다."""
    edges = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return float(edges.min()), float(edges.mean())


def marker_object_points(length_m: float) -> np.ndarray:
    h = length_m / 2.0
    # SOLVEPNP_IPPE_SQUARE 가 요구하는 순서 (TL, TR, BR, BL), 마커 좌표계: x 오른쪽, y 위, z 법선
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


@dataclass
class MarkerPose:
    R: np.ndarray  # (3,3) 카메라 좌표계에서 본 마커 회전
    t: np.ndarray  # (3,)  카메라 좌표계에서 본 마커 중심 [m]
    reproj_err_px: float

    @property
    def T(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T


def estimate_pose(
    corners: np.ndarray,
    length_m: float,
    K: np.ndarray,
    dist: np.ndarray | None = None,
    up_in_cam: np.ndarray | None = None,
) -> MarkerPose | None:
    """마커 한 개의 pose (T_cam_marker).

    length_m: 검은 테두리 한 변 길이 [m].
    up_in_cam: 카메라 좌표계로 표현한 '위쪽' 단위벡터. 평면 마커는 pose 해가 두 개 나오는데
      (멀고 작게 보일수록 구분이 어렵다), 상자 윗면은 위를 향한다는 사실로 올바른 해를 고른다.
      None 이면 재투영 오차가 작은 해를 쓴다.
    """
    dist = np.zeros(5) if dist is None else dist
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        marker_object_points(length_m),
        corners.reshape(4, 1, 2),
        K,
        dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if n == 0:
        return None
    cands = []
    for rvec, tvec, err in zip(rvecs, tvecs, np.asarray(errs).reshape(-1)):
        R, _ = cv2.Rodrigues(rvec)
        cands.append(MarkerPose(R=R, t=np.asarray(tvec).reshape(3), reproj_err_px=float(err)))
    if up_in_cam is None or len(cands) == 1:
        return min(cands, key=lambda c: c.reproj_err_px)
    return max(cands, key=lambda c: float(c.R[:, 2] @ up_in_cam))


def draw_roi(image: np.ndarray, roi) -> None:
    """검사 영역을 주황 테두리로 그린다 (영역 밖은 어둡게)."""
    h, w = image.shape[:2]
    box = roi_px(roi, w, h)
    if box is None:
        return
    x0, y0, x1, y1 = box
    mask = np.ones((h, w), bool); mask[y0:y1, x0:x1] = False
    image[mask] = (image[mask] * 0.45).astype(image.dtype)
    cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), (0, 165, 255), max(1, round(3 * max(h, w) / 1920)))


def draw_detections(image: np.ndarray, found: dict[int, np.ndarray]) -> np.ndarray:
    """검출 결과를 image(BGR) 위에 직접 그린다: 초록 테두리, ID, 화면상 짧은 변(px), 왼쪽 위 ID 목록.

    내부 파라미터 없이도 쓸 수 있는 표시만 한다 (GUI 미리보기 등). 거리·좌표는 preview.py.
    """
    s = max(image.shape[:2]) / 1920.0  # 해상도에 맞춰 선·글자 크기 조절
    thick, font = max(1, round(3 * s)), 0.9 * max(s, 0.5)
    for mid, corners in sorted(found.items()):
        pts = corners.astype(np.int32)
        cv2.polylines(image, [pts], True, (0, 255, 0), thick)
        cv2.circle(image, tuple(pts[0]), thick + 2, (0, 0, 255), -1)  # 첫 코너(TL) = 마커 방향
        label = f"ID{mid} {side_px(corners)[0]:.0f}px"
        org = tuple(int(v) for v in corners.min(0) - (0, 10 * max(s, 0.5)))
        cv2.putText(image, label, org, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 3)
        cv2.putText(image, label, org, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 255, 0), thick)
    status = f"ArUco: {sorted(found)}" if found else "ArUco: no marker"
    org = (int(20 * max(s, 0.5)), int(40 * max(s, 0.5)))
    cv2.putText(image, status, org, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 3)
    cv2.putText(image, status, org, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 255, 255), thick)
    return image
