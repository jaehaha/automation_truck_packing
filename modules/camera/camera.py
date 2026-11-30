"""카메라 (손목 카메라 + 전체뷰 카메라) 장치 인터페이스.

frame()    -> 지금 프레임 (H×W×3 uint8)
markers()  -> 검출된 ArUco 마커 목록 [(id, xyz_cf, yaw_cf)] — 전부 Container Frame 좌표계로 통일
boxes()    -> 같은 검출 결과의 자세한 버전 [box_pose.BoxTop] (center_base 가 곧 CF 좌표)

검출·pose 추정은 전부 `aruco_utils.py` + `box_pose.locate_boxes` 를 쓴다 (도구·sim 스크립트와 같은 코드).
  - 마커 딕셔너리 DICT_5X5_50, 코너 서브픽셀 보정, SOLVEPNP_IPPE_SQUARE (위쪽 법선으로 해 선택)
  - depth 가 있으면 (D435Camera) 거리는 depth 중앙값에서 얻는다 → 1 m 거리 RGB 만 쓸 때의 10~20 mm 오차를 줄임
  - box_pose 의 'base0' 좌표계 자리에 CF 를 넣어 쓴다 (카메라→CF extrinsic, rail_pos=0, 위쪽 = CF +z)

카메라 종류:
  RealCamera  — OpenCV VideoCapture (USB 웹캠 등). 내부 파라미터 K 를 직접 넣어야 한다.
  D435Camera  — Intel RealSense D435 (pyrealsense2). K·왜곡은 장치에서 읽고, depth 정렬 사용 가능.
  SimCamera   — MuJoCo 모델 안의 카메라 렌더링. K·extrinsic 은 모델에서 계산.
  DualCamera  — 실물 + 시뮬. frame()/markers() 는 실물 기준.

extrinsic (카메라→CF 4x4):
  - 전체뷰(가벽 위) 카메라: 고정값 `transform.OVERVIEW_CAM_IN_CF`, 또는 recalibrate_extrinsics_from_fiducials()
  - 손목 카메라: 팔이 움직이므로 callable 로 넘긴다. 예) lambda: eef_pose_in_cf() @ cf.WRIST_CAM_IN_EEF
"""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Union

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "transform"))
import transform as cf                                    # noqa: E402

Extrinsic = Union[np.ndarray, Callable[[], np.ndarray]]
UP_IN_CF = np.array([0.0, 0.0, 1.0])                     # 상자 윗면 법선 = CF +z


class Camera(ABC):
    @abstractmethod
    def frame(self) -> np.ndarray: ...
    @abstractmethod
    def markers(self) -> list[tuple[int, np.ndarray, float]]: ...


class _ArucoCamera(Camera):
    """ArUco 검출 → CF 변환 공통부. 하위 클래스는 _grab() (color BGR, depth_m|None) 과 K, dist 를 제공."""

    K: np.ndarray
    dist: np.ndarray

    def _init_aruco(self, extrinsics_cam_to_cf: Extrinsic | None, marker_size_m: float | None,
                    marker_size_by_id: dict[int, float] | None):
        import aruco_utils as au
        self._au = au
        self._detector = au.make_detector()
        self.extr: Extrinsic = extrinsics_cam_to_cf if extrinsics_cam_to_cf is not None else cf.OVERVIEW_CAM_IN_CF
        self.marker_size = marker_size_m if marker_size_m is not None else cf.ARUCO_BOX_SIZE_M
        self.marker_size_by_id = dict(marker_size_by_id or {})

    @abstractmethod
    def _grab(self) -> tuple[np.ndarray, np.ndarray | None]:
        """(color BGR, 컬러에 정렬된 depth [m] 또는 None)."""

    def frame(self):
        return self._grab()[0]

    def T_cf_cam(self) -> np.ndarray:
        return np.asarray(self.extr() if callable(self.extr) else self.extr, float)

    def boxes(self, color: np.ndarray | None = None, depth_m: np.ndarray | None = None):
        """프레임 한 장에서 보이는 모든 마커 → [BoxTop] (center_base = CF 좌표, yaw_rad = CF z 축 둘레)."""
        import box_pose as bp
        if color is None:
            color, depth_m = self._grab()
        calib = bp.Calibration(T_base0_cam=self.T_cf_cam(), up_in_base=UP_IN_CF.copy(),
                               marker_length_m=self.marker_size,
                               marker_length_by_id=self.marker_size_by_id)
        return bp.locate_boxes(color, self.K, self.dist, calib, rail_pos=0.0,
                               depth_m=depth_m, detector=self._detector)

    def markers(self):
        """ArUco 검출 → [(id, xyz_cf, yaw_cf)]. 못 보면 빈 리스트. 화면상 큰 마커(신뢰도 높음)부터."""
        boxes = sorted(self.boxes(), key=lambda b: -b.side_px)
        return [(b.marker_id, b.center_base, float(b.yaw_rad)) for b in boxes]

    def recalibrate_extrinsics_from_fiducials(self, color: np.ndarray | None = None) -> np.ndarray:
        """프레임에 붙여 둔 고정 마커 (transform.ARUCO_FIDUCIAL_IDS) 들을 보고 extr 재추정.
        고정(전체뷰) 카메라 전용. 마커는 윗면이 +z, 마커 x 축 = CF +x 로 붙였다고 가정."""
        import cv2
        if not cf.ARUCO_FIDUCIAL_IDS:
            raise RuntimeError("transform.ARUCO_FIDUCIAL_IDS 가 비어 있음. 고정 마커 위치를 등록한다.")
        if color is None:
            color = self.frame()
        obj_pts, img_pts = [], []
        for mid, corners in self._au.detect(self._detector, color).items():
            if mid not in cf.ARUCO_FIDUCIAL_IDS:
                continue
            size = self.marker_size_by_id.get(mid, self.marker_size)
            obj_pts.extend(np.asarray(cf.ARUCO_FIDUCIAL_IDS[mid], float) + self._au.marker_object_points(size))
            img_pts.extend(corners)
        if len(obj_pts) < 4:   # 가능하면 2개 이상 — 한 개면 평면 pose 모호성이 남는다
            raise RuntimeError(f"유효 fiducial 모서리 {len(obj_pts)} 개 — 최소 4개 필요")
        ok, rvec, tvec = cv2.solvePnP(np.asarray(obj_pts, np.float64), np.asarray(img_pts, np.float64),
                                      self.K, self.dist)
        if not ok:
            raise RuntimeError("solvePnP 실패")
        R, _ = cv2.Rodrigues(rvec)
        # solvePnP 는 CF→cam 을 돌려줌. 우리는 cam→CF 가 필요.
        T = np.eye(4)
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ tvec.ravel()
        self.extr = T
        return T


class SimCamera(_ArucoCamera):
    """MuJoCo 모델 안의 카메라 (wrist, overview, rgb 등) 로 렌더링.

    markers() 는 렌더링한 영상에 실물과 같은 검출 코드를 돌린다. 모델 상자에 마커 텍스처가 없으면 빈 리스트.
    K 는 카메라 fovy, extrinsic 은 매 호출마다 현재 data 의 카메라 pose (MW → CF) 로 계산.
    """

    def __init__(self, model, data, cam_name: str = "wrist", width: int = 640, height: int = 480,
                 marker_size_m: float | None = None, marker_size_by_id: dict[int, float] | None = None):
        import math
        import mujoco
        self.m, self.d, self.cam_name = model, data, cam_name
        self._renderer = mujoco.Renderer(model, width=width, height=height)
        self._cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if self._cam_id < 0:
            raise ValueError(f"모델에 카메라 '{cam_name}' 없음")
        f = height / (2 * math.tan(math.radians(float(model.cam_fovy[self._cam_id])) / 2))
        self.K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        self.dist = np.zeros(5)
        self._init_aruco(self._sim_extrinsic, marker_size_m, marker_size_by_id)

    def frame(self):
        """RGB (MuJoCo 렌더러 출력 그대로)."""
        import mujoco
        mujoco.mj_forward(self.m, self.d)
        self._renderer.update_scene(self.d, camera=self.cam_name)
        return self._renderer.render()

    def _grab(self):
        return np.ascontiguousarray(self.frame()[..., ::-1]), None   # 검출은 BGR 로

    def _sim_extrinsic(self) -> np.ndarray:
        T = np.eye(4)
        # MuJoCo 카메라 (-z 전방, y 위) → OpenCV (z 전방, y 아래)
        T[:3, :3] = self.d.cam_xmat[self._cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = cf.mw_to_cf(self.d.cam_xpos[self._cam_id])
        return T


class RealCamera(_ArucoCamera):
    """실물: OpenCV VideoCapture (USB) + ArUco 검출 → Container Frame 좌표.

    camera_matrix: 3x3 내부 파라미터 (체커보드/ChArUco 캘리브레이션 결과). D435 면 D435Camera 를 쓴다.
    extrinsics_cam_to_cf: 4x4 또는 그걸 돌려주는 callable (손목 카메라).
    """

    def __init__(self, device: int = 0, role: str = "overview",
                 camera_matrix: np.ndarray | None = None,
                 dist_coeffs: np.ndarray | None = None,
                 extrinsics_cam_to_cf: Extrinsic | None = None,
                 marker_size_m: float | None = None,
                 marker_size_by_id: dict[int, float] | None = None):
        import cv2
        if camera_matrix is None:
            raise ValueError("camera_matrix (내부 파라미터, 3x3) 필요. "
                             "OpenCV 체커보드 캘리브레이션으로 얻는다. D435 는 D435Camera 사용.")
        self.role = role
        self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            raise RuntimeError(f"카메라 {device} 를 열 수 없음")
        self.K = np.asarray(camera_matrix, float)
        self.dist = np.asarray(dist_coeffs if dist_coeffs is not None else np.zeros(5), float)
        self._init_aruco(extrinsics_cam_to_cf, marker_size_m, marker_size_by_id)

    def _grab(self):
        ok, img = self.cap.read()
        if not ok:
            raise RuntimeError("카메라에서 프레임을 못 가져옴")
        return img, None

    def close(self):
        self.cap.release()


class D435Camera(_ArucoCamera):
    """Intel RealSense D435 컬러(1920×1080) + 선택적 depth. K·왜곡은 장치에서 읽는다 (realsense_io.D435)."""

    def __init__(self, role: str = "overview", with_depth: bool = True,
                 extrinsics_cam_to_cf: Extrinsic | None = None,
                 marker_size_m: float | None = None,
                 marker_size_by_id: dict[int, float] | None = None,
                 width: int = 1920, height: int = 1080, fps: int = 30):
        from realsense_io import D435
        self.role = role
        self.dev = D435(with_depth=with_depth, width=width, height=height, fps=fps)
        self.K, self.dist = self.dev.K, self.dev.dist
        self._frames = self.dev.frames()
        self._init_aruco(extrinsics_cam_to_cf, marker_size_m, marker_size_by_id)

    def _grab(self):
        f = next(self._frames)
        return f.color, f.depth_m

    def close(self):
        self.dev.close()


class DualCamera(Camera):
    """실물 + 시뮬. frame() 과 markers() 는 실물 기준."""

    def __init__(self, real: Camera, sim: Camera):
        self.real, self.sim = real, sim

    def frame(self):
        return self.real.frame()

    def markers(self):
        return self.real.markers()
