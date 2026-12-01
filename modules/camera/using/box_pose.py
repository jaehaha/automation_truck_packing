"""마커 pose -> 상자 윗면 중심 -> Piper 베이스 좌표 변환.

좌표계 정의
  cam   : D435 컬러 카메라 (z 전방, x 오른쪽, y 아래). 트럭에 고정.
  base0 : 레일 위치 0 일 때의 Piper 베이스 좌표계. 트럭에 고정된 기준 좌표계로 쓴다.
  base  : 현재 레일 위치에서의 Piper 베이스 좌표계. base0 를 레일 축 방향으로 rail_pos 만큼 평행이동한 것.

  p_base = T_base0_cam · p_cam − rail_axis_in_base · rail_pos

카메라→CF 보정은 calibration/calibrate.py 가 맡는다 (이 파일은 계산 라이브러리).

코드에서:
  calib = Calibration(T_base0_cam=T_cf_cam, up_in_base=[0, 0, 1], marker_length_m=0.05)
  boxes = locate_boxes(color, K, dist, calib, rail_pos=0.0)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import sys

CAM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAM_DIR))

import aruco_utils as au  # noqa: E402


@dataclass
class Calibration:
    T_base0_cam: np.ndarray = field(default_factory=lambda: np.eye(4))
    rail_axis_in_base: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    # 베이스 좌표계에서 '위쪽'(상자 윗면 법선) 방향. Piper 를 천장에 거꾸로 달면 [0, 0, -1].
    up_in_base: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    marker_length_m: float = 0.05
    marker_length_by_id: dict[int, float] = field(default_factory=dict)

    @staticmethod
    def load(path: str | Path) -> "Calibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
        return Calibration(
            T_base0_cam=np.asarray(d["T_base0_cam"], float),
            rail_axis_in_base=unit(d["rail_axis_in_base"]),
            up_in_base=unit(d["up_in_base"]),
            marker_length_m=float(d["marker_length_m"]),
            marker_length_by_id={int(k): float(v) for k, v in d.get("marker_length_by_id", {}).items()},
        )

    def save(self, path: str | Path) -> None:
        d = dict(
            T_base0_cam=self.T_base0_cam.tolist(),
            rail_axis_in_base=self.rail_axis_in_base.tolist(),
            up_in_base=self.up_in_base.tolist(),
            marker_length_m=self.marker_length_m,
            marker_length_by_id={str(k): v for k, v in self.marker_length_by_id.items()},
        )
        Path(path).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

    def T_base_cam(self, rail_pos: float) -> np.ndarray:
        """현재 레일 위치(rail_pos [m])에서 베이스 좌표계로 본 카메라."""
        T = self.T_base0_cam.copy()
        T[:3, 3] -= self.rail_axis_in_base * rail_pos
        return T

    def length_for(self, marker_id: int) -> float:
        return self.marker_length_by_id.get(marker_id, self.marker_length_m)


@dataclass
class BoxTop:
    marker_id: int
    center_base: np.ndarray  # 상자 윗면 중심 = 마커 중심, Piper 베이스 좌표 [m]
    yaw_rad: float  # 위쪽 축 둘레의 상자 방향 (마커 x 축 기준, 베이스 좌표계)
    tilt_deg: float  # 마커 법선과 위쪽 방향의 각도. 평평하게 놓인 상자면 0 에 가깝다 (이상치 검사용)
    center_cam: np.ndarray
    side_px: float  # 화면상 가장 짧은 변 길이
    range_source: str  # 'depth' 또는 'rgb' (거리를 어디서 얻었는지)
    rgb_depth_gap_m: float | None = None  # RGB pose 거리와 depth 거리의 차이


def _square_center(corners: np.ndarray) -> np.ndarray:
    """대각선의 교점. 원근이 있으면 네 코너의 평균은 마커 중심의 투영과 다르다."""
    a, b, c, d = corners
    l1 = np.cross([*a, 1.0], [*c, 1.0])
    l2 = np.cross([*b, 1.0], [*d, 1.0])
    p = np.cross(l1, l2)
    return p[:2] / p[2]


def _depth_center(corners_px: np.ndarray, corners_norm: np.ndarray, depth_m: np.ndarray) -> np.ndarray | None:
    """마커 영역의 depth 중앙값으로 마커 중심의 카메라 좌표를 구한다.

    방향은 RGB 코너(서브픽셀)에서, 거리는 depth 에서 얻는다. RGB 만 쓰면 마커가 작게 보일수록
    거리 오차가 cm 단위로 커진다(sim 결과 참고).
    """
    mask = np.zeros(depth_m.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(corners_px).astype(np.int32), 1)
    z = depth_m[(mask > 0) & (depth_m > 0)]
    if z.size < 20:
        return None
    x, y = _square_center(corners_norm)
    return np.array([x, y, 1.0]) * float(np.median(z))


def locate_boxes(
    color: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray | None,
    calib: Calibration,
    rail_pos: float,
    depth_m: np.ndarray | None = None,
    detector: cv2.aruco.ArucoDetector | None = None,
    roi=None,
) -> list[BoxTop]:
    """프레임 한 장에서 보이는 모든 마커의 상자 윗면 중심을 Piper 베이스 좌표로 돌려준다.

    depth_m: 컬러에 정렬된 z-depth [m] (없으면 RGB pose 만 사용).
    roi: 검사 영역 (x0, y0, x1, y1), 프레임 비율 (aruco_utils.detect 참고).
    """
    detector = detector or au.make_detector()
    dist = np.zeros(5) if dist is None else dist
    T_base_cam = calib.T_base_cam(rail_pos)
    R_base_cam = T_base_cam[:3, :3]
    up_cam = R_base_cam.T @ calib.up_in_base

    boxes = []
    for mid, corners in sorted(au.detect(detector, color, roi).items()):
        pose = au.estimate_pose(corners, calib.length_for(mid), K, dist, up_in_cam=up_cam)
        if pose is None:
            continue
        p_cam, source, gap = pose.t, "rgb", None
        if depth_m is not None:
            norm = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, dist).reshape(4, 2)
            p_depth = _depth_center(corners, norm, depth_m)
            if p_depth is not None:
                gap = float(np.linalg.norm(p_depth) - np.linalg.norm(pose.t))
                p_cam, source = p_depth, "depth"

        R_base_marker = R_base_cam @ pose.R
        up = calib.up_in_base
        x_axis = R_base_marker[:, 0]
        x_flat = x_axis - (x_axis @ up) * up  # 위쪽 축에 수직인 평면으로 투영
        # 평면 안의 기준 축 (e1, e2): up 이 z 이면 e1 = x, e2 = y
        e1 = np.eye(3)[int(np.argmin(np.abs(up)))]
        e1 = e1 - (e1 @ up) * up
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        boxes.append(BoxTop(
            marker_id=mid,
            center_base=T_base_cam[:3, :3] @ p_cam + T_base_cam[:3, 3],
            yaw_rad=math.atan2(x_flat @ e2, x_flat @ e1),
            tilt_deg=math.degrees(math.acos(np.clip(R_base_marker[:, 2] @ up, -1, 1))),
            center_cam=p_cam,
            side_px=au.side_px(corners)[0],
            range_source=source,
            rgb_depth_gap_m=gap,
        ))
    return boxes


# ---------------------------------------------------------------- 외부 파라미터 보정

def rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """고정축 XYZ (roll, pitch, yaw) [rad] -> R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
