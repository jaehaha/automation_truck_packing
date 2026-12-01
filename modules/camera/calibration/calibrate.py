"""overview 카메라 보정: 카메라 → 컨테이너 좌표계(CF). 사용법: 설명서.md

  python modules/camera/calibration/calibrate.py            # 보정 창: (영역 드래그) → 캡처 → 마커마다 좌표 입력 → 보정 → 저장
  python modules/camera/calibration/calibrate.py selftest   # 하드웨어 없이 계산 검증
  python modules/camera/calibration/output.py               # 보정 결과 확인: 마커 옆에 CF 좌표를 실시간 표시

좌표계
  cam   : overview 카메라 (OpenCV 규약: z 전방, x 오른쪽, y 아래)
  CF    : 컨테이너 좌표계 (modules/transform/transform.py). 원점 = 바깥 프레임 문 쪽·가까운 벽·바닥 모서리,
          x = 문→정면 벽, y = 가까운 벽→먼 벽, z = 위. 단위 m (화면 입력·출력은 mm).
  piper : 지금 레일 위치에서의 PiPER 베이스 좌표계 (SDK 의 EndPose 기준). 레일을 따라 같이 움직인다.

  p_cf    = T_cf_cam · p_cam                                    (이 프로그램이 T_cf_cam 을 구해 camera_config.json 에 저장)
  p_piper = R_cf_baseᵀ · (p_cf − base_at_rail0 − rail_axis · rail)   (camera_config.json 의 "piper")

코드에서
  from calibrate import Coordinates          # sys.path 에 modules/camera/calibration
  co = Coordinates.load()
  co.cam_to_cf(xyz_cam);  co.cf_to_piper([0.6, 0.3, 0.14], rail_mm=250.0);  co.piper_to_cf(...)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import tkinter as tk
from collections import deque
from dataclasses import dataclass, field
from tkinter import messagebox, ttk
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CAM_DIR = HERE.parent
sys.path.insert(0, str(CAM_DIR / "using"))
sys.path.insert(0, str(CAM_DIR.parent / "transform"))

import aruco_utils as au      # noqa: E402
import box_pose as bp         # noqa: E402
import devices                # noqa: E402
import transform as cf        # noqa: E402

CONFIG_PATH = CAM_DIR / "camera_config.json"
ROLE = "overview"
UP = np.array([0.0, 0.0, 1.0])
FLOOR_Z_MM = 40.0          # 바닥판 윗면 (stacking.FLOOR). 좌표 입력에서 z 를 생략하면 이 값


@dataclass
class Coordinates:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]                       # K 가 맞는 해상도 (w, h)
    T_cf_cam: np.ndarray | None = None                # 카메라→CF. None = 아직 calibrate 안 함
    roi: tuple | None = None                          # 마커 검사 영역 (x0, y0, x1, y1) 프레임 비율. None = 전체
    base_at_rail0_cf: np.ndarray = field(default_factory=lambda: np.array([0.210, 0.280, 0.672]))
    rail_axis_cf: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    R_cf_base: np.ndarray = field(default_factory=lambda: bp.rpy_to_R(math.pi, 0.0, 0.0))
    marker_size_m: float = cf.ARUCO_BOX_SIZE_M
    marker_size_by_id: dict[int, float] = field(default_factory=dict)
    calib_marker_size_m: float | None = None          # 보정용 마커 한 변 (상자 마커와 다를 때). None = marker_size_m

    # ---------------------------------------------------------------- 설정 파일
    @staticmethod
    def load(path: Path = CONFIG_PATH) -> "Coordinates":
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        rc = cfg.get("roles", {}).get(ROLE, {})
        if rc.get("K") is None or rc.get("image_size") is None:
            raise RuntimeError(f"{path} 의 roles.{ROLE} 에 K / image_size 가 없다.")
        pm = cfg.get("piper", {})
        axis = np.asarray(pm.get("rail_axis_cf", [1, 0, 0]), float)
        T = rc.get("T_cf_cam")
        return Coordinates(
            K=np.asarray(rc["K"], float),
            dist=np.asarray(rc.get("dist") or np.zeros(5), float),
            image_size=tuple(rc["image_size"]),
            T_cf_cam=None if T is None else np.asarray(T, float),
            roi=None if rc.get("roi") is None else tuple(float(v) for v in rc["roi"]),
            base_at_rail0_cf=np.asarray(pm.get("base_at_rail0_cf_m", [0.210, 0.280, 0.672]), float),
            rail_axis_cf=axis / np.linalg.norm(axis),
            R_cf_base=bp.rpy_to_R(*np.radians(pm.get("base_rpy_deg", [180, 0, 0]))),
            marker_size_m=float(cfg.get("marker_size_m") or cf.ARUCO_BOX_SIZE_M),
            marker_size_by_id={int(k): float(v) for k, v in (cfg.get("marker_size_by_id") or {}).items()},
            calib_marker_size_m=cfg.get("calibration_marker_size_m"),
        )

    def save_extrinsic(self, path: Path = CONFIG_PATH) -> None:
        self._save_role(path, T_cf_cam=self.T_cf_cam.tolist())

    def save_roi(self, path: Path = CONFIG_PATH) -> None:
        self._save_role(path, roi=None if self.roi is None else [round(float(v), 4) for v in self.roi])

    @staticmethod
    def _save_role(path: Path, **values) -> None:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg.setdefault("roles", {}).setdefault(ROLE, {}).update(values)
        Path(path).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def size_of(self, marker_id: int) -> float:
        return self.marker_size_by_id.get(marker_id, self.marker_size_m)

    def K_for(self, w: int, h: int) -> np.ndarray:
        """프레임 해상도에 맞춘 K. 보정 해상도와 가로세로 비가 다르면 쓸 수 없다."""
        w0, h0 = self.image_size
        if abs(w0 / h0 - w / h) > 1e-3:
            raise RuntimeError(f"프레임 {w}x{h} 는 K 를 구한 {w0}x{h0} 와 비율이 달라 변환할 수 없다. "
                               f"camera_config.json 의 roles.{ROLE}.capture_size 를 {w0}x{h0} 로 둘 것.")
        s = w / w0
        return self.K * np.array([[s], [s], [1.0]])

    # ---------------------------------------------------------------- CF ↔ PiPER 베이스
    def T_cf_base(self, rail_mm: float) -> np.ndarray:
        """지금 레일 위치에서 CF 로 본 PiPER 베이스."""
        T = np.eye(4)
        T[:3, :3] = self.R_cf_base
        T[:3, 3] = self.base_at_rail0_cf + self.rail_axis_cf * (rail_mm / 1000.0)
        return T

    def cf_to_piper(self, xyz_cf, rail_mm: float) -> np.ndarray:
        T = self.T_cf_base(rail_mm)
        return T[:3, :3].T @ (np.asarray(xyz_cf, float) - T[:3, 3])

    def piper_to_cf(self, xyz_piper, rail_mm: float) -> np.ndarray:
        T = self.T_cf_base(rail_mm)
        return T[:3, :3] @ np.asarray(xyz_piper, float) + T[:3, 3]

    def yaw_cf_to_piper(self, yaw_cf: float) -> float:
        d = self.R_cf_base.T @ np.array([math.cos(yaw_cf), math.sin(yaw_cf), 0.0])
        return math.atan2(d[1], d[0])

    def cam_to_cf(self, xyz_cam) -> np.ndarray:
        self._need_extrinsic()
        return self.T_cf_cam[:3, :3] @ np.asarray(xyz_cam, float) + self.T_cf_cam[:3, 3]

    def _need_extrinsic(self):
        if self.T_cf_cam is None:
            raise RuntimeError("카메라→CF 보정이 없다. 먼저 calibration/calibrate.py 를 실행할 것.")

    # ---------------------------------------------------------------- 카메라→CF 보정
    def calibrate(self, corners_by_id: dict[int, np.ndarray], centers_cf: dict[int, np.ndarray],
                  image_wh: tuple[int, int]) -> dict:
        """중심의 CF 좌표를 아는 마커 3개 이상의 화면 코너로 T_cf_cam 을 구한다.

        corners_by_id: {id: (4,2) 코너 px}.  centers_cf: {id: 마커 중심 xyz [m]}.
        마커 크기는 calib_marker_size_m (없으면 marker_size_m).
        마커는 윗면이 위(CF +z)를 보게 평평하게 놓는다. 놓인 방향(yaw)은 입력하지 않아도 된다 — 계산한다.
        반환: 재투영 RMS [px], 마커별 중심 오차 [mm], 카메라 위치, 마커별 yaw.
        """
        K = self.K_for(*image_wh)
        size = float(self.calib_marker_size_m or self.marker_size_m)   # 보정용 마커는 모두 같은 크기
        ids = sorted(set(corners_by_id) & set(centers_cf))
        if len(ids) < 3:
            raise RuntimeError(f"좌표를 아는 마커가 3개 이상 필요하다 (지금 {len(ids)}개).")
        P_cf = np.array([centers_cf[m] for m in ids], float)
        d = P_cf - P_cf.mean(axis=0)
        if np.linalg.svd(d, compute_uv=False)[1] < 0.02:
            raise RuntimeError("마커들이 거의 한 줄에 있다. 삼각형이 되게 놓을 것.")
        img = {m: np.asarray(corners_by_id[m], float) for m in ids}

        # 1) 초기해: 마커를 하나씩 풀어 얻은 카메라 좌표의 중심 3개 이상을 CF 중심에 겹친다 (Kabsch)
        P_cam = np.array([au.estimate_pose(img[m], size, K, self.dist).t for m in ids])
        dc = P_cam - P_cam.mean(axis=0)
        U, _, Vt = np.linalg.svd(dc.T @ d)
        S = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ S @ U.T                                 # cam → CF
        t = P_cf.mean(axis=0) - R @ P_cam.mean(axis=0)

        # 2) 마커가 놓인 방향(yaw)을 지금 해에서 읽고, 모든 코너로 다듬기를 되풀이한다
        img_all = np.concatenate([img[m] for m in ids])
        yaws: dict[int, float] = {}
        for _ in range(3):
            obj = []
            for m in ids:
                pose = au.estimate_pose(img[m], size, K, self.dist, up_in_cam=R.T @ UP)
                x_cf = R @ pose.R[:, 0]
                yaws[m] = math.atan2(x_cf[1], x_cf[0])
                c, s_ = math.cos(yaws[m]), math.sin(yaws[m])
                Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
                obj.append(np.asarray(centers_cf[m], float) + au.marker_object_points(size) @ Rz.T)
            obj_all = np.concatenate(obj)
            rvec, tvec = cv2.Rodrigues(R.T)[0], (-R.T @ t).reshape(3, 1)
            _, rvec, tvec = cv2.solvePnP(obj_all, img_all, K, self.dist, rvec, tvec, useExtrinsicGuess=True,
                                         flags=cv2.SOLVEPNP_ITERATIVE)
            R = cv2.Rodrigues(rvec)[0].T
            t = -R @ np.asarray(tvec).reshape(3)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        self.T_cf_cam = T
        proj, _ = cv2.projectPoints(obj_all, rvec, tvec, K, self.dist)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_all) ** 2, axis=1))))
        # 마커를 하나씩 따로 풀어 CF 로 옮겼을 때 입력한 위치와 얼마나 다른가 (마커 사이 일관성)
        per_marker = {}
        for m in ids:
            pose = au.estimate_pose(img[m], size, K, self.dist, up_in_cam=R.T @ UP)
            per_marker[m] = float(np.linalg.norm(self.cam_to_cf(pose.t) - centers_cf[m]) * 1000)
        return dict(ids=ids, rms_px=rms, per_marker_mm=per_marker, cam_pos_cf=t.copy(),
                    yaw_deg={m: math.degrees(y) for m, y in yaws.items()})


# ==================================================================== 카메라 캡처

def open_overview():
    key = devices.saved_key(ROLE)
    dev = devices.resolve(key if key is not None else devices.default_key(ROLE))
    if dev is None:
        raise SystemExit("overview 카메라를 찾을 수 없다. GUI 의 Camera 화면에서 고르거나 연결을 확인할 것 "
                         "(python modules/camera/using/devices.py 로 목록).")
    if "depth" in dev.label or " IR" in dev.label:
        print(f"주의: overview 장치가 '{dev.label}' 다. 저장된 K 는 D435 RGB 용이라 좌표가 틀린다 — "
              f"GUI 의 Camera 화면에서 'D435 RGB' 를 고를 것.", flush=True)
    cap = devices.open_capture(cv2, dev, devices.capture_size(ROLE))
    if cap is None:
        raise SystemExit(f"{dev.node} ({dev.label}) 를 열 수 없다. GUI 미리보기가 켜져 있으면 Stop 할 것.")
    for _ in range(10):   # 자동 노출이 안정될 때까지 버린다
        cap.read()
    return cap, dev


def grab(cap, n: int) -> list[np.ndarray]:
    frames, misses = [], 0
    while len(frames) < n and misses < 30:
        ok, f = cap.read()
        if ok:
            frames.append(f)
        else:
            misses += 1
    if len(frames) < n:
        raise SystemExit("카메라에서 프레임을 읽을 수 없다.")
    return frames


def duplicate_ids(frame: np.ndarray, detector=None, roi=None) -> dict[int, int]:
    """한 프레임에 같은 ID 가 둘 이상 보이면 {id: 개수}. aruco_utils.detect 는 ID 별로 하나만 남기므로 따로 센다."""
    detector = au.make_detector() if detector is None else detector
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    box = au.roi_px(roi, gray.shape[1], gray.shape[0])
    if box is not None:
        gray = gray[box[1]:box[3], box[0]:box[2]]
    _, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    counts = {int(i): int(n) for i, n in zip(*np.unique(ids.ravel(), return_counts=True))}
    return {i: n for i, n in counts.items() if n > 1}


def mean_corners(frames: list[np.ndarray], want: set[int] | None = None, roi=None) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """여러 프레임의 코너 평균 (정지 장면). 절반 이상의 프레임에서 보인 마커만 쓴다."""
    detector, acc = au.make_detector(), {}
    for f in frames:
        for mid, c in au.detect(detector, f, roi).items():
            if want is None or mid in want:
                acc.setdefault(mid, []).append(c)
    counts = {mid: len(v) for mid, v in acc.items()}
    return {mid: np.mean(v, axis=0) for mid, v in acc.items() if len(v) * 2 >= len(frames)}, counts


# ==================================================================== 실행

def _mm(v) -> str:
    return "(" + ", ".join(f"{x * 1000:+8.1f}" for x in v) + ")"


class CalibrationWindow:
    """보정 창: 왼쪽 카메라 화면, 오른쪽 마커별 좌표 입력. 캡처 → 입력 → 보정 → 저장."""

    VIEW_W, N_FRAMES = 960, 30

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("overview 카메라 보정")
        self.co = Coordinates.load()
        self.cap, self.dev = open_overview()
        self.size_mm = (self.co.calib_marker_size_m or self.co.marker_size_m) * 1000
        self.detector = au.make_detector()
        self.latest: deque = deque(maxlen=1)
        self.collect: list | None = None          # 캡처 중이면 프레임이 쌓인다
        self.frozen = None                        # (그린 화면, {id: 코너}) — 캡처한 뒤 입력하는 동안 고정
        self.rows: dict[int, tuple[tk.StringVar, tk.StringVar, tk.StringVar]] = {}
        self.annotator = None                     # 저장 뒤 CF 좌표 표시용
        self.drag = None                          # 영역 드래그 중: (x0, y0, x1, y1) 화면 비율
        self.scale = 1.0                          # 표시 배율 (화면 px / 프레임 px)
        self.stop = threading.Event()
        self._build()
        threading.Thread(target=self._capture_loop, daemon=True).start()
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._tick()

    # ---------------------------------------------------------------- 화면 구성
    def _build(self):
        from PIL import Image, ImageTk
        self._Image, self._ImageTk = Image, ImageTk
        self.view = tk.Label(self.root, bg="black", width=self.VIEW_W, height=self.VIEW_W * 9 // 16)
        self.view.grid(row=0, column=0, rowspan=2, padx=6, pady=6, sticky="n")
        self.view.bind("<ButtonPress-1>", self._drag_start)
        self.view.bind("<B1-Motion>", self._drag_move)
        self.view.bind("<ButtonRelease-1>", self._drag_end)
        side = ttk.Frame(self.root, padding=6)
        side.grid(row=0, column=1, sticky="nsew")
        ttk.Label(side, text=f"{self.dev.label} ({self.dev.node}) · 보정용 마커 {self.size_mm:g} mm").pack(anchor="w")
        ttk.Label(side, text="0. (선택) 화면에서 드래그해 마커를 검사할 영역을 정한다 — 바로 저장되고 GUI·output.py 도 같이 쓴다\n"
                             "1. 마커 3개가 보이면 [캡처]  2. 각 마커 정중앙의 CF 좌표(mm) 입력, 안 쓸 마커는 비워 둠\n"
                             "3. [보정] 결과 확인  4. [저장]", justify="left").pack(anchor="w", pady=(2, 6))
        row = ttk.Frame(side); row.pack(anchor="w")
        self.roi_label = ttk.Label(row, text=""); self.roi_label.pack(side="left")
        ttk.Button(row, text="영역 지우기", command=self._clear_roi).pack(side="left", padx=4)
        self._show_roi()
        row = ttk.Frame(side); row.pack(anchor="w", pady=(4, 0))
        self.btn_capture = ttk.Button(row, text="캡처", command=self._capture); self.btn_capture.pack(side="left")
        ttk.Button(row, text="다시 찍기", command=self._unfreeze).pack(side="left", padx=4)
        self.table = ttk.Frame(side); self.table.pack(anchor="w", pady=6)
        for c, h in enumerate(("ID", "화면 (px)", "x", "y", "z")):
            ttk.Label(self.table, text=h, width=9 if c == 1 else 6, anchor="center").grid(row=0, column=c)
        row = ttk.Frame(side); row.pack(anchor="w")
        self.btn_calib = ttk.Button(row, text="보정", command=self._calibrate, state="disabled"); self.btn_calib.pack(side="left")
        self.btn_save = ttk.Button(row, text="저장", command=self._save, state="disabled"); self.btn_save.pack(side="left", padx=4)
        self.show_cf = tk.BooleanVar(value=False)
        ttk.Checkbutton(side, text=f"저장한 보정으로 CF 좌표 표시 ({self.size_mm:g} mm 마커 기준)",
                        variable=self.show_cf).pack(anchor="w", pady=(6, 0))
        self.out = tk.Text(side, width=58, height=10, state="disabled", font=("TkFixedFont", 9))
        self.out.pack(anchor="w", pady=6)
        self.status = ttk.Label(side, text="", wraplength=440, justify="left"); self.status.pack(anchor="w")
        if self.co.T_cf_cam is not None:
            self._enable_cf_view()
            self._say("저장된 보정이 있다. 새로 보정하려면 [캡처]부터.")

    def _say(self, text: str):
        self.status.config(text=text)

    def _print(self, text: str):
        self.out.config(state="normal"); self.out.delete("1.0", "end"); self.out.insert("end", text); self.out.config(state="disabled")

    # ---------------------------------------------------------------- 카메라
    def _capture_loop(self):
        while not self.stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                continue
            self.latest.append(frame)
            if self.collect is not None and len(self.collect) < self.N_FRAMES:
                self.collect.append(frame)

    def _tick(self):
        if self.frozen is not None:
            img = self.frozen[0]
        elif self.latest:
            img = self.latest[-1].copy()
            if self.show_cf.get() and self.annotator is not None:
                self.annotator.annotate(img)
            else:
                au.draw_roi(img, self.co.roi)
                au.draw_detections(img, au.detect(self.detector, img, self.co.roi))
            if self.drag is not None:
                h, w = img.shape[:2]
                x0, y0, x1, y1 = self.drag
                cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 255, 255), 3)
        else:
            img = None
        if img is not None:
            h, w = img.shape[:2]
            s = self.scale = self.VIEW_W / w
            img = cv2.cvtColor(cv2.resize(img, (self.VIEW_W, int(h * s))), cv2.COLOR_BGR2RGB)
            photo = self._ImageTk.PhotoImage(self._Image.fromarray(img), master=self.view)
            self.view.config(image=photo, width=photo.width(), height=photo.height()); self.view.image = photo
        if self.collect is not None and len(self.collect) >= self.N_FRAMES:
            frames, self.collect = self.collect, None
            self._captured(frames)
        self.root.after(33, self._tick)

    # ---------------------------------------------------------------- 검사 영역
    def _frac(self, event) -> tuple[float, float]:
        if not self.latest:
            return 0.0, 0.0
        h, w = self.latest[-1].shape[:2]
        return min(max(event.x / (w * self.scale), 0.0), 1.0), min(max(event.y / (h * self.scale), 0.0), 1.0)

    def _drag_start(self, event):
        if self.frozen is None:
            x, y = self._frac(event)
            self.drag = (x, y, x, y)

    def _drag_move(self, event):
        if self.drag is not None:
            self.drag = self.drag[:2] + self._frac(event)

    def _drag_end(self, event):
        if self.drag is None:
            return
        x0, y0, x1, y1 = self.drag
        self.drag = None
        roi = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if au.roi_px(roi, 1920, 1080) is None:   # 너무 작은 드래그(클릭)는 무시
            return
        self.co.roi = roi
        self.co.save_roi()
        self._show_roi()
        if self.annotator is not None:
            self.annotator.roi = roi

    def _clear_roi(self):
        self.co.roi = None
        self.co.save_roi()
        self._show_roi()
        if self.annotator is not None:
            self.annotator.roi = None

    def _show_roi(self):
        if self.co.roi is None:
            self.roi_label.config(text="검사 영역: 전체 화면")
        else:
            x0, y0, x1, y1 = (round(v * 100) for v in self.co.roi)
            self.roi_label.config(text=f"검사 영역: 가로 {x0}~{x1}%, 세로 {y0}~{y1}% (저장됨)")

    # ---------------------------------------------------------------- 단계
    def _capture(self):
        self.frozen, self.collect = None, []
        self.btn_capture.config(state="disabled")
        self._say(f"{self.N_FRAMES} 프레임 모으는 중 …")

    def _captured(self, frames):
        self.btn_capture.config(state="normal")
        corners, _ = mean_corners(frames, roi=self.co.roi)
        view = frames[-1].copy()
        au.draw_roi(view, self.co.roi)
        au.draw_detections(view, corners)
        self.frozen = (view, corners)
        old = {m: tuple(v.get() for v in vars_) for m, vars_ in self.rows.items()}
        for w in list(self.table.grid_slaves()):
            if int(w.grid_info()["row"]) > 0:
                w.destroy()
        self.rows = {}
        for r, mid in enumerate(sorted(corners), start=1):
            u, v = corners[mid].mean(axis=0)
            x, y, z = old.get(mid, ("", "", f"{FLOOR_Z_MM:g}"))
            vars_ = (tk.StringVar(value=x), tk.StringVar(value=y), tk.StringVar(value=z))
            ttk.Label(self.table, text=str(mid), width=6, anchor="center").grid(row=r, column=0)
            ttk.Label(self.table, text=f"{u:.0f}, {v:.0f}", width=9, anchor="center").grid(row=r, column=1)
            for c, var in enumerate(vars_, start=2):
                ttk.Entry(self.table, textvariable=var, width=6, justify="right").grid(row=r, column=c, padx=1)
            self.rows[mid] = vars_
        n = len(corners)
        self.btn_calib.config(state="normal" if n >= 3 else "disabled")
        self.btn_save.config(state="disabled")
        dup = duplicate_ids(frames[-1], self.detector, self.co.roi)
        if dup:
            msg = ", ".join(f"ID {i} 가 {k}개" for i, k in sorted(dup.items()))
            self._say(f"같은 ID 가 여러 개 보인다 ({msg}). 어느 것이 어느 좌표인지 알 수 없어 하나만 쓰인다 — "
                      f"서로 다른 ID 의 마커로 바꾸고 [캡처] 다시.")
            messagebox.showwarning("보정", f"같은 ID 의 마커가 여러 개 보인다: {msg}.\n보정 마커는 서로 다른 ID 여야 한다.",
                                   parent=self.root)
        elif n >= 3:
            self._say(f"보이는 마커 {sorted(corners)}. 좌표를 입력하고 [보정].")
        else:
            self._say(f"마커가 {n}개만 보인다 {sorted(corners)}. 3개 이상이 보여야 한다 — 놓고 [캡처] 다시.")

    def _unfreeze(self):
        self.frozen = None
        self._say("")

    def _centers(self) -> dict[int, np.ndarray]:
        centers = {}
        for mid, (vx, vy, vz) in self.rows.items():
            tx, ty, tz = (v.get().strip() for v in (vx, vy, vz))
            if not tx and not ty:
                continue
            try:
                centers[mid] = np.array([float(tx), float(ty), float(tz) if tz else FLOOR_Z_MM]) / 1000.0
            except ValueError:
                raise ValueError(f"ID {mid}: x, y, z 는 숫자(mm) 여야 한다. 안 쓸 마커는 x, y 를 비워 둔다.")
        return centers

    def _calibrate(self):
        try:
            centers = self._centers()
            view, corners = self.frozen
            self.result = self.co.calibrate(corners, centers, view.shape[1::-1])
        except (ValueError, RuntimeError) as e:
            messagebox.showerror("보정", str(e), parent=self.root)
            return
        res = self.result
        lines = [f"재투영 RMS = {res['rms_px']:.2f} px" + ("   ← 크다. 좌표·마커 크기 확인" if res["rms_px"] > 2.0 else "")]
        for mid, e in res["per_marker_mm"].items():
            lines.append(f"ID {mid:2d}: 입력 위치와의 차이 {e:5.1f} mm, 놓인 방향 {res['yaw_deg'][mid]:+6.1f}°")
        lines.append(f"카메라 위치 (CF, mm) = {_mm(res['cam_pos_cf'])}")
        self._print("\n".join(lines))
        self.btn_save.config(state="normal")
        self._say("결과가 괜찮으면 [저장]. 카메라 위치가 실제 단 자리와 비슷한지 볼 것.")

    def _save(self):
        self.co.save_extrinsic()
        self._enable_cf_view()
        self.frozen = None
        self.btn_save.config(state="disabled")
        self._say(f"저장: {CONFIG_PATH.name} roles.{ROLE}.T_cf_cam. 화면에 CF 좌표가 표시된다 "
                  f"(상자의 {self.co.marker_size_m * 1000:g} mm 마커는 output.py 로 확인).")

    def _enable_cf_view(self):
        from preview import PreviewAnnotator
        self.annotator = PreviewAnnotator("overview")
        self.annotator.T_cf_cam = self.co.T_cf_cam
        self.annotator.marker_size, self.annotator.marker_size_by_id = float(self.size_mm / 1000), {}
        self.annotator.roi = self.co.roi
        self.show_cf.set(True)

    def _close(self):
        self.stop.set()
        self.cap.release()
        self.root.destroy()


def run() -> None:
    root = tk.Tk()
    try:
        CalibrationWindow(root)
    except SystemExit as e:
        root.destroy()
        raise SystemExit(e)
    root.mainloop()


def selftest() -> None:
    """하드웨어 없이: 합성 장면에서 보정 → 새 마커의 CF → PiPER 변환이 참값을 복원하는지 확인."""
    rng = np.random.default_rng(0)
    K = np.array([[1366.07, 0, 968.26], [0, 1362.91, 580.29], [0, 0, 1.0]])
    size = 0.05
    size_c = 0.048                                    # 보정용 마커는 상자 마커(size)와 크기가 다르다
    co = Coordinates(K=K, dist=np.zeros(5), image_size=(1920, 1080), marker_size_m=size, calib_marker_size_m=size_c)
    # 참값: 가벽 위 카메라가 문 쪽을 35° 내려다봄
    cam_pos, target = np.array([1.232, 0.42, 0.6725]), np.array([0.45, 0.28, 0.04])
    z = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    x = np.cross(z, UP); x /= np.linalg.norm(x)
    R_cf_cam = np.stack([x, np.cross(z, x), z], axis=1)

    def corners_of(center, yaw, size=size):
        c, s = math.cos(yaw), math.sin(yaw)
        pts = center + au.marker_object_points(size) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T
        pc = (pts - cam_pos) @ R_cf_cam
        return pc[:, :2] / pc[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]

    # 바닥(z = 40)의 마커 3개, 방향은 제각각 (입력하지 않는다)
    truth = {0: (np.array([0.20, 0.15, 0.04]), 0.3), 1: (np.array([0.75, 0.42, 0.04]), math.radians(100)),
             2: (np.array([0.50, 0.10, 0.04]), math.radians(-140))}
    obs = {m: corners_of(xyz, yaw, size_c) + rng.normal(0, 0.15, (4, 2)) for m, (xyz, yaw) in truth.items()}
    res = co.calibrate(obs, {m: xyz for m, (xyz, _) in truth.items()}, (1920, 1080))
    dpos = np.linalg.norm(co.T_cf_cam[:3, 3] - cam_pos) * 1000
    dang = math.degrees(math.acos(np.clip((np.trace(co.T_cf_cam[:3, :3].T @ R_cf_cam) - 1) / 2, -1, 1)))
    dyaw = max(abs((res["yaw_deg"][m] - math.degrees(yaw) + 180) % 360 - 180) for m, (_, yaw) in truth.items())
    print(f"보정: RMS {res['rms_px']:.2f} px, 카메라 위치 오차 {dpos:.1f} mm, 방향 오차 {dang:.2f}°, 마커 yaw 오차 {dyaw:.2f}°")
    assert dpos < 10 and dang < 0.5 and dyaw < 1.0

    # 보정에 안 쓴 마커 (높이 100 mm 상자 위): 코너 → pose → CF → PiPER (베이스는 천장에 거꾸로, 레일 +x)
    truth_cf, yaw, rail = np.array([0.60, 0.20, 0.14]), math.radians(40), 250.0
    pose = au.estimate_pose(corners_of(truth_cf, yaw), size, K, None, up_in_cam=co.T_cf_cam[:3, :3].T @ UP)
    got_cf = co.cam_to_cf(pose.t)
    got_p = co.cf_to_piper(got_cf, rail)
    truth_p = np.array([0.60 - 0.210 - 0.25, -(0.20 - 0.280), -(0.14 - 0.672)])   # Rx(180°): y, z 부호 반전
    err = (got_cf - truth_cf) * 1000
    print(f"상자 위 마커: CF 오차 (x, y, z) = ({err[0]:+.1f}, {err[1]:+.1f}, {err[2]:+.1f}) mm, "
          f"PiPER {_mm(got_p)} (참값 {_mm(truth_p)}) mm")
    assert np.linalg.norm(err) < 8 and np.linalg.norm(got_p - truth_p) < 0.008
    assert np.allclose(co.piper_to_cf(co.cf_to_piper(truth_cf, rail), rail), truth_cf)
    assert abs(co.yaw_cf_to_piper(yaw) + yaw) < 1e-9          # 거꾸로 달린 베이스에서는 yaw 부호가 반대
    for bad in ({0: truth[0][0], 1: truth[1][0]}, {m: np.array([0.2 + 0.2 * m, 0.2, 0.04]) for m in truth}):
        try:
            co.calibrate(obs, bad, (1920, 1080))
            raise AssertionError("2개 / 한 줄 입력을 거부해야 한다")
        except RuntimeError:
            pass
    print("통과")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="overview 카메라 → 컨테이너 좌표계 보정 (설명서.md)")
    ap.add_argument("cmd", nargs="?", choices=["selftest"], help="없으면 보정 창. selftest = 하드웨어 없이 계산 검증")
    selftest() if ap.parse_args().cmd else run()
