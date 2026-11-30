"""overview 카메라 → 컨테이너 좌표계(CF) → PiPER 베이스 좌표 변환. 사용법: coordinates.md

좌표계
  cam   : overview 카메라 (OpenCV 규약: z 전방, x 오른쪽, y 아래)
  CF    : 컨테이너 좌표계 (modules/transform/transform.py). 원점 = 바깥 프레임 문 쪽·가까운 벽·바닥 모서리,
          x = 문→정면 벽, y = 가까운 벽→먼 벽, z = 위. 단위 m.
  piper : 지금 레일 위치에서의 PiPER 베이스 좌표계 (SDK 의 EndPose 기준). 레일을 따라 같이 움직인다.

  p_cf    = T_cf_cam · p_cam                                    (calibrate 가 T_cf_cam 을 구해 저장)
  p_piper = R_cf_baseᵀ · (p_cf − base_at_rail0 − rail_axis · rail)   (camera_config.json 의 "piper")

CLI (저장소 루트에서, 길이 단위 mm)
  python modules/camera/coordinates.py calibrate --marker 0 300 280 40 --marker 1 900 120 40
  python modules/camera/coordinates.py locate --rail-mm 250
  python modules/camera/coordinates.py convert --cf 600 300 140 --rail-mm 250
  python modules/camera/coordinates.py selftest

코드에서
  from coordinates import Coordinates
  co = Coordinates.load()
  for m in co.locate(frame_bgr, rail_mm=250.0):      # frame: overview 카메라 프레임
      m.xyz_cf, m.xyz_piper, m.yaw_cf, m.yaw_piper
  co.cf_to_piper([0.6, 0.3, 0.14], rail_mm=250.0)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CAM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAM_DIR))
sys.path.insert(0, str(CAM_DIR.parent / "transform"))

import aruco_utils as au      # noqa: E402
import box_pose as bp         # noqa: E402
import devices                # noqa: E402
import transform as cf        # noqa: E402

CONFIG_PATH = CAM_DIR / "camera_config.json"
ROLE = "overview"
UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Marker:
    marker_id: int
    xyz_cf: np.ndarray               # 마커 중심 (= 상자 윗면 중심), CF [m]
    yaw_cf: float                    # 마커 x 축의 방향, CF z 축 둘레 [rad]
    xyz_piper: np.ndarray | None     # 같은 점, PiPER 베이스 좌표 [m] (rail_mm 을 줬을 때)
    yaw_piper: float | None          # 마커 x 축의 방향, PiPER 베이스 z 축 둘레 [rad]
    tilt_deg: float                  # 마커 법선과 CF +z 의 각. 평평한 상자면 0 근처 (크면 검출 이상)
    side_px: float                   # 화면상 가장 짧은 변


@dataclass
class Coordinates:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]                       # K 가 맞는 해상도 (w, h)
    T_cf_cam: np.ndarray | None = None                # 카메라→CF. None = 아직 calibrate 안 함
    base_at_rail0_cf: np.ndarray = field(default_factory=lambda: np.array([0.210, 0.280, 0.672]))
    rail_axis_cf: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    R_cf_base: np.ndarray = field(default_factory=lambda: bp.rpy_to_R(math.pi, 0.0, 0.0))
    marker_size_m: float = cf.ARUCO_BOX_SIZE_M
    marker_size_by_id: dict[int, float] = field(default_factory=dict)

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
            base_at_rail0_cf=np.asarray(pm.get("base_at_rail0_cf_m", [0.210, 0.280, 0.672]), float),
            rail_axis_cf=axis / np.linalg.norm(axis),
            R_cf_base=bp.rpy_to_R(*np.radians(pm.get("base_rpy_deg", [180, 0, 0]))),
            marker_size_m=float(cfg.get("marker_size_m") or cf.ARUCO_BOX_SIZE_M),
            marker_size_by_id={int(k): float(v) for k, v in (cfg.get("marker_size_by_id") or {}).items()},
        )

    def save_extrinsic(self, path: Path = CONFIG_PATH) -> None:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg.setdefault("roles", {}).setdefault(ROLE, {})["T_cf_cam"] = self.T_cf_cam.tolist()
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
            raise RuntimeError("카메라→CF 보정이 없다. 먼저 `coordinates.py calibrate` 를 실행할 것.")

    # ---------------------------------------------------------------- 마커 → CF → PiPER
    def locate(self, frame: np.ndarray, rail_mm: float | None = None, detector=None) -> list[Marker]:
        """프레임(BGR) 한 장에서 보이는 모든 마커의 CF 좌표와 (rail_mm 을 주면) PiPER 베이스 좌표."""
        self._need_extrinsic()
        h, w = frame.shape[:2]
        calib = bp.Calibration(T_base0_cam=self.T_cf_cam, up_in_base=UP.copy(),
                               marker_length_m=self.marker_size_m, marker_length_by_id=self.marker_size_by_id)
        out = []
        for b in bp.locate_boxes(frame, self.K_for(w, h), self.dist, calib, 0.0, detector=detector):
            piper = None if rail_mm is None else self.cf_to_piper(b.center_base, rail_mm)
            yaw_p = None if rail_mm is None else self.yaw_cf_to_piper(b.yaw_rad)
            out.append(Marker(b.marker_id, b.center_base, float(b.yaw_rad), piper, yaw_p, b.tilt_deg, b.side_px))
        return out

    # ---------------------------------------------------------------- 카메라→CF 보정
    def calibrate(self, corners_by_id: dict[int, np.ndarray], refs: dict[int, tuple], image_wh: tuple[int, int]) -> dict:
        """CF 위치를 아는 기준 마커들의 화면 코너로 T_cf_cam 을 구한다.

        corners_by_id: {id: (4,2) 코너 px}.  refs: {id: (xyz_cf [m], yaw_rad)} — 마커는 윗면이 CF +z 를 보게 평평하게 두고,
        yaw = 위에서 내려다볼 때 마커 x 축(마커의 오른쪽)이 CF +x 에서 반시계로 돈 각.
        반환: 재투영 RMS [px], 마커별 중심 오차 [mm] 등.
        """
        K = self.K_for(*image_wh)
        ids = sorted(set(corners_by_id) & set(refs))
        if not ids:
            raise RuntimeError("기준 마커가 하나도 보이지 않는다.")
        obj, img = [], []
        for mid in ids:
            xyz, yaw = refs[mid]
            c, s = math.cos(yaw), math.sin(yaw)
            Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            obj.append(np.asarray(xyz, float) + au.marker_object_points(self.size_of(mid)) @ Rz.T)
            img.append(np.asarray(corners_by_id[mid], float))
        obj_all, img_all = np.concatenate(obj), np.concatenate(img)

        def reproj(rvec, tvec) -> float:
            proj, _ = cv2.projectPoints(obj_all, rvec, tvec, K, self.dist)
            return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_all) ** 2, axis=1))))

        # 1) 초기해: 마커 하나의 pose 로 CF→cam 을 만든다. 평면 마커는 해가 두 개라서, 모든 마커의 두 해를 다 만들어 보고
        #    카메라가 마커 윗면 쪽(+z)에 있으면서 전체 코너의 재투영 오차가 가장 작은 것을 고른다.
        cands = []
        for mid in ids:
            xyz, yaw = refs[mid]
            c, s = math.cos(yaw), math.sin(yaw)
            T_cf_marker = np.eye(4)
            T_cf_marker[:3, :3], T_cf_marker[:3, 3] = [[c, -s, 0], [s, c, 0], [0, 0, 1.0]], xyz
            _, rvecs, tvecs, _ = cv2.solvePnPGeneric(au.marker_object_points(self.size_of(mid)),
                                                     np.asarray(corners_by_id[mid], float).reshape(4, 1, 2),
                                                     K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            for rv, tv in zip(rvecs, tvecs):
                T_cam_marker = np.eye(4)
                T_cam_marker[:3, :3], T_cam_marker[:3, 3] = cv2.Rodrigues(rv)[0], np.asarray(tv).reshape(3)
                T_cam_cf = T_cam_marker @ np.linalg.inv(T_cf_marker)
                rvec, tvec = cv2.Rodrigues(T_cam_cf[:3, :3])[0], T_cam_cf[:3, 3].reshape(3, 1)
                above = float(np.linalg.inv(T_cam_cf)[2, 3]) > xyz[2]
                cands.append((above, -reproj(rvec, tvec), rvec, tvec))
        _, _, rvec, tvec = max(cands, key=lambda c: (c[0], c[1]))
        # 2) 모든 마커의 코너로 다듬기
        if len(ids) > 1:
            _, rvec, tvec = cv2.solvePnP(obj_all, img_all, K, self.dist, rvec, tvec, useExtrinsicGuess=True,
                                         flags=cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4)
        T[:3, :3] = R.T                                   # solvePnP 는 CF→cam. 저장은 cam→CF.
        T[:3, 3] = -R.T @ np.asarray(tvec).reshape(3)
        self.T_cf_cam = T
        rms = reproj(rvec, tvec)
        # 마커를 하나씩 따로 풀어 CF 로 옮겼을 때 입력한 위치와 얼마나 다른가 (마커 사이 일관성)
        per_marker = {}
        up_cam = T[:3, :3].T @ UP
        for mid, corners in zip(ids, img):
            pose = au.estimate_pose(corners, self.size_of(mid), K, self.dist, up_in_cam=up_cam)
            if pose is not None:
                per_marker[mid] = float(np.linalg.norm(self.cam_to_cf(pose.t) - refs[mid][0]) * 1000)
        return dict(ids=ids, rms_px=rms, per_marker_mm=per_marker, cam_pos_cf=T[:3, 3].copy())


# ==================================================================== 카메라 캡처

def open_overview():
    key = devices.saved_key(ROLE)
    dev = devices.resolve(key if key is not None else devices.default_key(ROLE))
    if dev is None:
        raise SystemExit("overview 카메라를 찾을 수 없다. GUI 의 Camera 화면에서 고르거나 연결을 확인할 것 "
                         "(python modules/camera/devices.py 로 목록).")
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


def mean_corners(frames: list[np.ndarray], want: set[int] | None = None) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """여러 프레임의 코너 평균 (정지 장면). 절반 이상의 프레임에서 보인 마커만 쓴다."""
    detector, acc = au.make_detector(), {}
    for f in frames:
        for mid, c in au.detect(detector, f).items():
            if want is None or mid in want:
                acc.setdefault(mid, []).append(c)
    counts = {mid: len(v) for mid, v in acc.items()}
    return {mid: np.mean(v, axis=0) for mid, v in acc.items() if len(v) * 2 >= len(frames)}, counts


# ==================================================================== CLI

def _mm(v) -> str:
    return "(" + ", ".join(f"{x * 1000:+8.1f}" for x in v) + ")"


def cmd_calibrate(args) -> None:
    co = Coordinates.load()
    refs = {}
    for spec in args.marker:
        if len(spec) not in (4, 5):
            raise SystemExit("--marker 는 `ID X Y Z [YAW_DEG]` (mm, CF 기준 마커 중심).")
        refs[int(spec[0])] = (np.array(spec[1:4], float) / 1000.0, math.radians(float(spec[4]) if len(spec) == 5 else 0.0))
    if args.image:
        frames = [cv2.imread(p) for p in args.image]
        if any(f is None for f in frames):
            raise SystemExit("읽을 수 없는 이미지가 있다.")
    else:
        cap, dev = open_overview()
        print(f"{dev.label} ({dev.node}) 에서 {args.frames} 프레임 수집 …", flush=True)
        frames = grab(cap, args.frames)
        cap.release()
    corners, counts = mean_corners(frames, set(refs))
    for mid in sorted(refs):
        n = counts.get(mid, 0)
        print(f"  ID {mid}: {n}/{len(frames)} 프레임" + ("" if mid in corners else "  ← 사용 안 함 (절반 미만)"))
    h, w = frames[0].shape[:2]
    res = co.calibrate(corners, refs, (w, h))
    print(f"사용한 마커 {res['ids']}, 재투영 RMS = {res['rms_px']:.2f} px")
    for mid, e in res["per_marker_mm"].items():
        print(f"  ID {mid}: 단독 추정과 입력 위치의 차이 {e:.1f} mm")
    print(f"카메라 위치 (CF, mm) = {_mm(res['cam_pos_cf'])}")
    if len(res["ids"]) == 1:
        print("주의: 마커 1개로 보정했다. 멀리 떨어진 곳일수록 오차가 커진다 — 작업 영역 양 끝에 2~4개를 권장.")
    if res["rms_px"] > 2.0:
        print("주의: 재투영 오차가 크다. 마커 위치·방향(yaw)·크기(marker_size) 입력을 확인할 것.")
    if args.dry_run:
        print("(--dry-run: 저장하지 않음)")
        return
    co.save_extrinsic()
    print(f"-> {CONFIG_PATH} roles.{ROLE}.T_cf_cam")


def cmd_locate(args) -> None:
    co = Coordinates.load()
    co._need_extrinsic()
    detector = au.make_detector()
    if args.image:
        frames_iter = iter([[f for f in (cv2.imread(p) for p in args.image) if f is not None]])
        cap = None
    else:
        cap, dev = open_overview()
        print(f"{dev.label} ({dev.node}), rail = {args.rail_mm:g} mm", flush=True)
        frames_iter = iter(lambda: grab(cap, args.frames), None)
    try:
        for frames in frames_iter:
            per_id: dict[int, list[Marker]] = {}
            for f in frames:
                for m in co.locate(f, args.rail_mm, detector):
                    per_id.setdefault(m.marker_id, []).append(m)
            print(time.strftime("%H:%M:%S"), "(마커 없음)" if not per_id else "")
            for mid, ms in sorted(per_id.items()):
                xyz_cf = np.median([m.xyz_cf for m in ms], axis=0)
                xyz_p = np.median([m.xyz_piper for m in ms], axis=0)
                m = ms[len(ms) // 2]
                print(f"  ID {mid:2d}  CF {_mm(xyz_cf)} mm  yaw {math.degrees(m.yaw_cf):+6.1f}°   "
                      f"PiPER {_mm(xyz_p)} mm  yaw {math.degrees(m.yaw_piper):+6.1f}°   "
                      f"[{len(ms)}/{len(frames)} 프레임, tilt {m.tilt_deg:.0f}°, {m.side_px:.0f}px]")
            if not args.watch:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()


def cmd_convert(args) -> None:
    co = Coordinates.load()
    if (args.cf is None) == (args.piper is None):
        raise SystemExit("--cf X Y Z 또는 --piper X Y Z 중 하나를 준다 (mm).")
    if args.cf is not None:
        print(f"CF {_mm(np.array(args.cf) / 1000)} mm, rail {args.rail_mm:g} mm  ->  "
              f"PiPER {_mm(co.cf_to_piper(np.array(args.cf) / 1000, args.rail_mm))} mm")
    else:
        print(f"PiPER {_mm(np.array(args.piper) / 1000)} mm, rail {args.rail_mm:g} mm  ->  "
              f"CF {_mm(co.piper_to_cf(np.array(args.piper) / 1000, args.rail_mm))} mm")


def cmd_selftest(args) -> None:
    """하드웨어 없이: 합성 장면에서 calibrate → locate → PiPER 변환이 참값을 복원하는지 확인."""
    rng = np.random.default_rng(0)
    K = np.array([[1366.07, 0, 968.26], [0, 1362.91, 580.29], [0, 0, 1.0]])
    co = Coordinates(K=K, dist=np.zeros(5), image_size=(1920, 1080), marker_size_m=0.06)
    # 참값: 가벽 위 카메라가 문 쪽을 35° 내려다봄
    cam_pos, target = np.array([1.232, 0.42, 0.6725]), np.array([0.45, 0.28, 0.04])
    z = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    x = np.cross(z, UP); x /= np.linalg.norm(x)
    R_cf_cam = np.stack([x, np.cross(z, x), z], axis=1)
    T_true = np.eye(4); T_true[:3, :3], T_true[:3, 3] = R_cf_cam, cam_pos

    def corners_of(center, yaw, size):
        c, s = math.cos(yaw), math.sin(yaw)
        pts = center + au.marker_object_points(size) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T
        pc = (pts - cam_pos) @ R_cf_cam
        return pc[:, :2] / pc[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]

    refs = {0: (np.array([0.20, 0.15, 0.04]), 0.0), 1: (np.array([0.75, 0.42, 0.04]), math.radians(90)),
            2: (np.array([0.45, 0.28, 0.14]), math.radians(-30))}
    obs = {mid: corners_of(xyz, yaw, 0.06) + rng.normal(0, 0.15, (4, 2)) for mid, (xyz, yaw) in refs.items()}
    res = co.calibrate(obs, refs, (1920, 1080))
    dpos = np.linalg.norm(co.T_cf_cam[:3, 3] - cam_pos) * 1000
    dang = math.degrees(math.acos(np.clip((np.trace(co.T_cf_cam[:3, :3].T @ R_cf_cam) - 1) / 2, -1, 1)))
    print(f"calibrate: RMS {res['rms_px']:.2f} px, 카메라 위치 오차 {dpos:.1f} mm, 방향 오차 {dang:.2f}°")
    assert dpos < 10 and dang < 0.5

    # 새 마커 하나: 코너 → pose → CF → PiPER (베이스는 천장에 거꾸로, 레일 +x)
    truth_cf, yaw, rail = np.array([0.60, 0.20, 0.14]), math.radians(40), 250.0
    pose = au.estimate_pose(corners_of(truth_cf, yaw, 0.06), 0.06, K, None, up_in_cam=co.T_cf_cam[:3, :3].T @ UP)
    got_cf = co.cam_to_cf(pose.t)
    got_p = co.cf_to_piper(got_cf, rail)
    truth_p = np.array([0.60 - 0.210 - 0.25, -(0.20 - 0.280), -(0.14 - 0.672)])   # Rx(180°): y, z 부호 반전
    print(f"locate: CF 오차 {np.linalg.norm(got_cf - truth_cf) * 1000:.1f} mm, "
          f"PiPER {_mm(got_p)} (참값 {_mm(truth_p)}) mm")
    assert np.linalg.norm(got_cf - truth_cf) < 0.005 and np.linalg.norm(got_p - truth_p) < 0.005
    assert np.allclose(co.piper_to_cf(co.cf_to_piper(truth_cf, rail), rail), truth_cf)
    assert abs(co.yaw_cf_to_piper(yaw) + yaw) < 1e-9          # 거꾸로 달린 베이스에서는 yaw 부호가 반대
    print("통과")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="CF 위치를 아는 기준 마커로 카메라→CF 를 구해 저장")
    c.add_argument("--marker", nargs="+", action="append", required=True, metavar="V",
                   help="ID X Y Z [YAW_DEG] — 마커 중심의 CF 좌표 (mm). 여러 번 줄 수 있다")
    c.add_argument("--frames", type=int, default=30)
    c.add_argument("--image", nargs="+", help="카메라 대신 쓸 이미지 파일")
    c.add_argument("--dry-run", action="store_true", help="결과만 보고 저장하지 않음")
    c.set_defaults(func=cmd_calibrate)

    l = sub.add_parser("locate", help="보이는 마커의 CF 좌표와 PiPER 베이스 좌표를 출력")
    l.add_argument("--rail-mm", type=float, required=True, help="지금 레일 위치 (아두이노 POSITION, mm)")
    l.add_argument("--frames", type=int, default=15, help="한 번 출력할 때 모으는 프레임 수 (중앙값)")
    l.add_argument("--watch", action="store_true", help="Ctrl+C 까지 계속")
    l.add_argument("--image", nargs="+", help="카메라 대신 쓸 이미지 파일")
    l.set_defaults(func=cmd_locate)

    v = sub.add_parser("convert", help="점 하나를 CF ↔ PiPER 베이스로 변환 (카메라 불필요)")
    v.add_argument("--cf", type=float, nargs=3, metavar=("X", "Y", "Z"))
    v.add_argument("--piper", type=float, nargs=3, metavar=("X", "Y", "Z"))
    v.add_argument("--rail-mm", type=float, required=True)
    v.set_defaults(func=cmd_convert)

    s = sub.add_parser("selftest", help="하드웨어 없이 변환 검증")
    s.set_defaults(func=cmd_selftest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
