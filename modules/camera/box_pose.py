"""마커 pose -> 상자 윗면 중심 -> Piper 베이스 좌표 변환.

좌표계 정의
  cam   : D435 컬러 카메라 (z 전방, x 오른쪽, y 아래). 트럭에 고정.
  base0 : 레일 위치 0 일 때의 Piper 베이스 좌표계. 트럭에 고정된 기준 좌표계로 쓴다.
  base  : 현재 레일 위치에서의 Piper 베이스 좌표계. base0 를 레일 축 방향으로 rail_pos 만큼 평행이동한 것.

  p_base = T_base0_cam · p_cam − rail_axis_in_base · rail_pos

modules/camera/calibration.json 에 T_base0_cam, 레일 축 방향, 위쪽 방향, 마커 크기를 저장한다.

사용:
  python modules/camera/box_pose.py selftest                       # 하드웨어 없이 변환 검증
  python modules/camera/box_pose.py calibrate --marker-id 0 --marker-mm 70 --xyz 0.30 0.00 -0.40 --rpy 0 0 0
  python modules/camera/box_pose.py live --rail 0.25

코드에서:
  calib = Calibration.load("calibration.json")
  boxes = locate_boxes(color, K, dist, calib, rail_pos, depth_m=aligned_depth)
"""
from __future__ import annotations

import argparse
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

DEFAULT_CALIB = CAM_DIR / "calibration.json"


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
) -> list[BoxTop]:
    """프레임 한 장에서 보이는 모든 마커의 상자 윗면 중심을 Piper 베이스 좌표로 돌려준다.

    depth_m: 컬러에 정렬된 z-depth [m] (없으면 RGB pose 만 사용).
    """
    detector = detector or au.make_detector()
    dist = np.zeros(5) if dist is None else dist
    T_base_cam = calib.T_base_cam(rail_pos)
    R_base_cam = T_base_cam[:3, :3]
    up_cam = R_base_cam.T @ calib.up_in_base

    boxes = []
    for mid, corners in sorted(au.detect(detector, color).items()):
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


def extrinsic_from_marker(T_cam_marker_list: list[np.ndarray], T_base_marker: np.ndarray, rail_pos: float,
                          rail_axis_in_base: np.ndarray) -> np.ndarray:
    """베이스 좌표계에서 pose 를 아는 기준 마커를 여러 프레임 관측해 T_base0_cam 을 구한다."""
    t = np.mean([T[:3, 3] for T in T_cam_marker_list], axis=0)
    U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in T_cam_marker_list], axis=0))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt  # 회전 평균
    T_cam_marker = np.eye(4)
    T_cam_marker[:3, :3], T_cam_marker[:3, 3] = R, t
    T_base0_marker = T_base_marker.copy()
    T_base0_marker[:3, 3] += rail_axis_in_base * rail_pos
    return T_base0_marker @ np.linalg.inv(T_cam_marker)


# ---------------------------------------------------------------- CLI

def cmd_calibrate(args: argparse.Namespace) -> None:
    from realsense_io import D435

    path = Path(args.calib)
    calib = Calibration.load(path) if path.exists() else Calibration()
    if args.rail_axis:
        calib.rail_axis_in_base = np.asarray(args.rail_axis, float) / np.linalg.norm(args.rail_axis)
    if args.up:
        calib.up_in_base = np.asarray(args.up, float) / np.linalg.norm(args.up)
    T_base_marker = np.eye(4)
    T_base_marker[:3, :3] = rpy_to_R(*np.radians(args.rpy))
    T_base_marker[:3, 3] = args.xyz
    # 기준 마커의 법선(z 축)을 pose 해 선택의 힌트로 쓴다. 카메라 방향을 아직 모르므로 재투영 오차로 고른다.
    detector, poses = au.make_detector(), []
    with D435() as cam:
        for frame in cam.frames(args.frames):
            corners = au.detect(detector, frame.color).get(args.marker_id)
            if corners is None:
                continue
            pose = au.estimate_pose(corners, args.marker_mm / 1000, cam.K, cam.dist)
            if pose is not None:
                poses.append(pose)
    if len(poses) < args.frames // 2:
        raise SystemExit(f"기준 마커 ID {args.marker_id} 가 {len(poses)}/{args.frames} 프레임에서만 보였다. 배치를 확인할 것.")
    calib.T_base0_cam = extrinsic_from_marker([p.T for p in poses], T_base_marker, args.rail, calib.rail_axis_in_base)
    calib.save(path)
    spread = np.std([p.t for p in poses], axis=0) * 1000
    print(f"{len(poses)} 프레임 사용, 마커 위치 표준편차 [mm] = {np.round(spread, 2)}")
    print(f"T_base0_cam =\n{np.round(calib.T_base0_cam, 4)}\n-> {path}")


def cmd_live(args: argparse.Namespace) -> None:
    from realsense_io import D435

    calib = Calibration.load(args.calib)
    detector = au.make_detector()
    with D435(with_depth=not args.no_depth) as cam:
        for frame in cam.frames(args.frames):
            boxes = locate_boxes(frame.color, cam.K, cam.dist, calib, args.rail, frame.depth_m, detector)
            print("  ".join(
                f"[{b.marker_id}] xyz=({b.center_base[0]:+.3f},{b.center_base[1]:+.3f},{b.center_base[2]:+.3f}) "
                f"yaw={math.degrees(b.yaw_rad):+.0f}° tilt={b.tilt_deg:.0f}° {b.side_px:.0f}px {b.range_source}"
                for b in boxes) or "(마커 없음)")


def cmd_selftest(args: argparse.Namespace) -> None:
    """sim 렌더러로 만든 프레임에서 알려진 상자 위치가 베이스 좌표로 복원되는지 확인한다."""
    sys.path.insert(0, str(CAM_DIR / "sim"))
    import sim_marker_sweep as sim

    K = sim.camera_matrix(1400.0)
    cond = sim.CONDITIONS["nominal"]
    rng = np.random.default_rng(1)
    worst = {"rgb": 0.0, "depth": 0.0}
    # world: z 위. 카메라는 (0, 0, 0.8) 에서 비스듬히 내려다본다. Piper 는 천장(z=1.0)에 거꾸로 달려 있고
    # 레일은 world x 방향이다. base0 원점 = world (0.2, 0.1, 1.0), base z 축 = world -z.
    R_world_base = np.diag([1.0, -1.0, -1.0])
    base0_origin = np.array([0.2, 0.1, 1.0])
    cam_pos = np.array([0.0, 0.0, 0.8])
    for _ in range(args.n):
        center = np.array([rng.uniform(0.5, 1.0), rng.uniform(-0.2, 0.2), 0.0])
        yaw, rail = rng.uniform(-math.pi, math.pi), rng.uniform(0.0, 0.6)
        R_cw = sim.look_at(cam_pos, np.array([0.75, 0.0, 0.0]))
        T_world_cam = np.eye(4)
        T_world_cam[:3, :3], T_world_cam[:3, 3] = R_cw.T, cam_pos
        T_world_base0 = np.eye(4)
        T_world_base0[:3, :3], T_world_base0[:3, 3] = R_world_base, base0_origin
        calib = Calibration(
            T_base0_cam=np.linalg.inv(T_world_base0) @ T_world_cam,
            rail_axis_in_base=np.array([1.0, 0.0, 0.0]),  # world x = base x
            up_in_base=np.array([0.0, 0.0, -1.0]),
            marker_length_m=0.05,
        )
        img = sim.render(sim.top_face_texture(2, 50.0, 80.0, cond), 80.0, K, R_cw, cam_pos, center, yaw, cond, rng)
        assert img is not None, "상자가 화면 밖"
        # 평면 z=0 의 정확한 z-depth 맵
        v, u = np.mgrid[0:sim.H_IMG, 0:sim.W]
        rays_w = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ R_cw
        depth = (-cam_pos[2] / rays_w[..., 2]).astype(np.float32)

        base_origin_world = base0_origin + np.array([rail, 0, 0])
        truth = R_world_base.T @ (center - base_origin_world)
        for name, d in (("rgb", None), ("depth", depth)):
            (box,) = locate_boxes(img, K, None, calib, rail, d)
            assert box.range_source == name
            err = np.linalg.norm(box.center_base - truth) * 1000
            worst[name] = max(worst[name], err)
            # yaw 는 '위쪽' 축 둘레로 재므로 base 가 뒤집혀 있어도 world yaw 와 같아야 한다.
            dyaw = (box.yaw_rad - yaw + math.pi) % (2 * math.pi) - math.pi
            assert abs(dyaw) < math.radians(5), f"yaw 오차 {math.degrees(dyaw):.1f}°"
            assert box.tilt_deg < 15, f"tilt {box.tilt_deg:.1f}°"
    print(f"{args.n}개 장면 통과. 최대 위치 오차: RGB 만 {worst['rgb']:.1f} mm, depth 사용 {worst['depth']:.1f} mm")
    assert worst["depth"] < 3.0, "depth 경로 오차가 예상보다 크다"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="베이스 좌표계에서 pose 를 아는 기준 마커로 T_base0_cam 을 구해 저장")
    c.add_argument("--calib", default=str(DEFAULT_CALIB))
    c.add_argument("--marker-id", type=int, required=True)
    c.add_argument("--marker-mm", type=float, required=True)
    c.add_argument("--xyz", type=float, nargs=3, required=True, help="기준 마커 중심, 현재 베이스 좌표 [m]")
    c.add_argument("--rpy", type=float, nargs=3, default=[0, 0, 0], help="기준 마커 자세, 베이스 좌표 [deg]")
    c.add_argument("--rail", type=float, default=0.0, help="보정 시점의 레일 위치 [m]")
    c.add_argument("--rail-axis", type=float, nargs=3, help="레일 + 방향 (베이스 좌표)")
    c.add_argument("--up", type=float, nargs=3, help="위쪽 방향 (베이스 좌표). 천장에 거꾸로 달면 0 0 -1")
    c.add_argument("--frames", type=int, default=30)
    c.set_defaults(func=cmd_calibrate)

    l = sub.add_parser("live", help="D435 에서 상자 윗면 중심을 베이스 좌표로 출력")
    l.add_argument("--calib", default=str(DEFAULT_CALIB))
    l.add_argument("--rail", type=float, required=True, help="현재 레일 위치 [m]")
    l.add_argument("--no-depth", action="store_true")
    l.add_argument("--frames", type=int, default=None)
    l.set_defaults(func=cmd_live)

    s = sub.add_parser("selftest", help="하드웨어 없이 sim 프레임으로 변환 검증")
    s.add_argument("-n", type=int, default=20)
    s.set_defaults(func=cmd_selftest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
