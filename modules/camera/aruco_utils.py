"""ArUco 공통 유틸: 검출기, 화면상 크기 계산, 마커 pose 추정.

sim(sim/), 실물 도구(tools/), box_pose.py, camera.py(RealCamera·D435Camera·SimCamera)가 같은 코드를 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DICT_ID = cv2.aruco.DICT_5X5_50
DICTIONARY = cv2.aruco.getPredefinedDictionary(DICT_ID)

# 실물 테스트 시트(aruco_5x5_test_A4.pdf)의 ID -> 검은 테두리 한 변 길이(mm)
SHEET_SIZES_MM = {0: 70, 1: 60, 2: 50, 3: 45, 4: 40, 5: 35, 6: 30, 7: 25, 8: 20}


def make_detector(dictionary: cv2.aruco.Dictionary = DICTIONARY) -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect(detector: cv2.aruco.ArucoDetector, image: np.ndarray) -> dict[int, np.ndarray]:
    """{marker_id: corners(4,2)} 를 돌려준다. 코너 순서는 TL, TR, BR, BL."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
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


def draw_detections(image: np.ndarray, found: dict[int, np.ndarray]) -> np.ndarray:
    """검출 결과를 image(BGR) 위에 직접 그린다: 초록 테두리, ID, 화면상 짧은 변(px), 왼쪽 위 ID 목록.

    내부 파라미터 없이도 쓸 수 있는 표시만 한다 (GUI 미리보기 등). 거리·좌표축은 tools/live_view.py.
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
