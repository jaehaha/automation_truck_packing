"""GUI 미리보기용 ArUco 표시: 마커 테두리·ID + 거리 + CF 좌표 (또는 카메라 좌표).

camera_config.json 의 역할(wrist / overview)별 설정을 읽는다.
  K, dist, image_size : 내부 파라미터 (체커보드 보정 결과를 직접 넣는다. overview 는 D435 공장값).
                        없거나 해상도 비율이 다르면 hfov_deg_guess 로 K 를 추정하고 화면에 "K est" 로 표시.
  T_cf_cam            : 카메라→CF 4x4. null 이면 overview 는 transform.OVERVIEW_CAM_IN_CF 를 쓴다.
                        항등행렬(미보정 placeholder)이면 CF 대신 카메라 좌표 "cam" 으로 표시.
  marker_size_m, marker_size_by_id : 마커 한 변 [m]. 없으면 transform.ARUCO_BOX_SIZE_M.
  roi                 : 마커 검사 영역 [x0, y0, x1, y1] (프레임 비율 0~1). 없으면 전체. calibrate.py 창에서 드래그로 정한다.

손목 카메라의 CF 좌표는 팔 관절 피드백 + 레일 위치 + hand-eye 보정이 있어야 해서 아직 카메라 좌표로 표시한다
(T_cf_cam 을 고정값으로 넣으면 그 값으로 CF 를 계산한다).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

CAM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAM_DIR))
sys.path.insert(0, str(CAM_DIR.parents[1] / "transform"))

import aruco_utils as au      # noqa: E402
import box_pose as bp         # noqa: E402
import transform as cf        # noqa: E402

CONFIG_PATH = CAM_DIR.parent / "camera_config.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_role(role: str, values: dict, path: Path = CONFIG_PATH) -> None:
    """camera_config.json 의 roles.<role> 에 values 를 덮어쓴다 (다른 키는 유지)."""
    cfg = load_config(path)
    cfg.setdefault("roles", {}).setdefault(role, {}).update(values)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class PreviewAnnotator:
    """프레임 한 장 → 검출 + 거리/좌표 계산 + 그리기. 캡처 스레드 하나당 하나씩 만든다."""

    def __init__(self, role: str, config: dict | None = None):
        cfg = load_config() if config is None else config
        self.role = role
        self.rc = cfg.get("roles", {}).get(role, {})
        self.marker_size = float(cfg.get("marker_size_m") or cf.ARUCO_BOX_SIZE_M)
        self.marker_size_by_id = {int(k): float(v) for k, v in (cfg.get("marker_size_by_id") or {}).items()}
        self.detector = au.make_detector()
        self.roi = self.rc.get("roi")            # 검사 영역 (없으면 전체)
        self._shape = None
        self.K = self.dist = None
        self.k_note = ""
        T = self.rc.get("T_cf_cam")
        if T is None and role == "overview":
            T = cf.OVERVIEW_CAM_IN_CF
        self.T_cf_cam = None if T is None or np.allclose(T, np.eye(4)) else np.asarray(T, float)
        self.notes: list[str] = []      # GUI 로그로 한 번 내보낼 안내
        self.found: dict[int, np.ndarray] = {}   # 마지막 annotate 의 {ID: 코너 픽셀 (4,2)}

    # ---------------------------------------------------------------- 내부 파라미터
    def _intrinsics(self, w: int, h: int):
        if self._shape == (w, h):
            return
        self._shape = (w, h)
        K, size = self.rc.get("K"), self.rc.get("image_size")
        if K is not None and size is not None and abs(size[0] / size[1] - w / h) < 1e-3:
            s = w / size[0]
            self.K = np.asarray(K, float) * np.array([[s], [s], [1.0]])
            self.dist = np.asarray(self.rc.get("dist") or np.zeros(5), float)
            self.k_note = ""
            self.notes.append(f"{self.role}: 보정된 K 사용 ({size[0]}x{size[1]} → {w}x{h})")
        else:
            hfov = float(self.rc.get("hfov_deg_guess", 69.0))
            f = (w / 2) / math.tan(math.radians(hfov) / 2)
            self.K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
            self.dist = np.zeros(5)
            self.k_note = "K est"
            why = "보정값 없음" if K is None else f"보정 해상도 {size} 와 비율이 다름"
            self.notes.append(f"{self.role}: K {why} → HFOV {hfov:g}° 로 추정 (거리 부정확). "
                              f"camera_config.json 의 roles.{self.role} 에 K / image_size 를 넣으면 정확해진다")
        if self.T_cf_cam is None:
            self.notes.append(f"{self.role}: 카메라→CF 보정 없음 → 카메라 좌표(cam)로 표시")

    # ---------------------------------------------------------------- 메인
    def annotate(self, frame: np.ndarray) -> list[dict]:
        """frame(BGR) 위에 그리고 [{id, dist_m, xyz, frame('CF'|'cam'), yaw_deg}] 를 돌려준다."""
        h, w = frame.shape[:2]
        self._intrinsics(w, h)
        found = self.found = au.detect(self.detector, frame, self.roi)
        results = []
        if self.T_cf_cam is not None and found:
            calib = bp.Calibration(T_base0_cam=self.T_cf_cam, up_in_base=np.array([0.0, 0.0, 1.0]),
                                   marker_length_m=self.marker_size, marker_length_by_id=self.marker_size_by_id)
            for b in bp.locate_boxes(frame, self.K, self.dist, calib, 0.0, detector=self.detector, roi=self.roi):
                results.append(dict(id=b.marker_id, dist_m=float(np.linalg.norm(b.center_cam)),
                                    xyz=b.center_base, frame="CF", yaw_deg=math.degrees(b.yaw_rad)))
        else:
            for mid, corners in sorted(found.items()):
                pose = au.estimate_pose(corners, self.marker_size_by_id.get(mid, self.marker_size), self.K, self.dist)
                if pose is not None:
                    results.append(dict(id=mid, dist_m=float(np.linalg.norm(pose.t)), xyz=pose.t,
                                        frame="cam", yaw_deg=None, pose=pose))
        self._draw(frame, found, {r["id"]: r for r in results})
        return results

    def _draw(self, img, found, info):
        s = max(img.shape[:2]) / 1920.0
        k = max(s, 0.5)
        thick, font = max(1, round(3 * s)), 0.8 * k
        au.draw_roi(img, self.roi)
        au.draw_detections(img, found)   # 테두리·ID·px·ID 목록
        for mid, corners in found.items():
            r = info.get(mid)
            if r is None:
                continue
            if "pose" in r:   # 카메라 좌표만 있을 때는 마커 좌표축도 그린다
                size = self.marker_size_by_id.get(mid, self.marker_size)
                cv2.drawFrameAxes(img, self.K, self.dist, cv2.Rodrigues(r["pose"].R)[0], r["pose"].t,
                                  size, max(1, thick))
            x, y, z = r["xyz"]
            approx = "~" if self.k_note else ""
            lines = [f"{approx}{r['dist_m']:.2f}m",
                     f"{r['frame']} {x:+.3f} {y:+.3f} {z:+.3f}" + (f" {r['yaw_deg']:+.0f}deg" if r["yaw_deg"] is not None else "")]
            org = np.array([corners[:, 0].min(), corners[:, 1].max() + 28 * k])
            for i, text in enumerate(lines):
                p = tuple(int(v) for v in org + (0, i * 30 * k))
                cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 3)
                cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 0), thick)
        tags = [t for t in (self.k_note, "" if self.T_cf_cam is not None else "no CF calib") if t]
        if tags:
            p = (int(20 * k), int(80 * k))
            text = " | ".join(tags)
            cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 3)
            cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 165, 255), thick)
