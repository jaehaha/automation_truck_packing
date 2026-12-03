"""skills — 팔(arm) 쪽 저수준 원자 동작. Packing/UnPacking 사이클의 arm-motion 단계.

manager/actions.py 가 이들을 순서대로 호출해 전체 사이클을 구성한다.
구체 구현은 전부 이 파일에만 있고, manager 쪽은 호출만 한다.

이 파일에는 **arm 움직임만** 담는다:
  * demo 기반     — 사용자 녹화 궤적/자세 재생 (mv_pos, approach_to_buffer)
  * 모드별 분기   — pack / unpack 인자로 방향·값 선택 (alignment, approach_to_box)
  * 상자 놓기     — put_to_buffer

흡착 ON/OFF 는 `modules/suction/suction.py` 의 Suction.grip()/un_grip() 로,
레일 이동은 `modules/rail/rail.py` 의 Rail.mv() 로 각각 분리.

좌표는 모두 Container Frame (CF). modules/transform/transform.py 가 변환.
저장된 자세·궤적은 manager/demos/*.npz (사용자 녹화). 아직 없으면 NotImplementedError.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .arm import JOINT_HI, JOINT_LO, MotionFault, joint_frames
    from .teleop import LIMITS_DEG      # 키보드 모드와 같은 한계 (모델 한계에서 1° 여유)
else:
    from arm import JOINT_HI, JOINT_LO, MotionFault, joint_frames
    from teleop import LIMITS_DEG

# cuRobo (solve_ik) 가 쓰는 torch.compile 은 작업 프로세스를 spawn 하며 실행 스크립트(__main__)를 다시 돌린다
# (GUI 작업 스크립트 = 팔 동작이 두 번). 끄면 첫 IK 도 40 s → 4 s. torch 를 처음 불러오기 전에 정해야 한다.
os.environ["TORCHDYNAMO_DISABLE"] = "1"

HERE = Path(__file__).resolve().parent              # modules/arm/
MODULES_DIR = HERE.parent                           # modules/
PROJECT_ROOT = MODULES_DIR.parent                   # 프로젝트 루트
DEMOS = PROJECT_ROOT / "manager" / "demos"

sys.path.insert(0, str(MODULES_DIR / "transform"))
import transform as cf                              # noqa: E402

# ===== 사용자 보정값 (실측·녹화로 채워 넣기) — 전부 CF 기준 m =====

# 접촉 전에 멈추는 호버 높이 (PACK_Z 는 align_real 이 쓴다)
ALIGN_OFFSET_PACK_Z: float = 0.020     # 접촉 자세에서 컵 축 반대로 20 mm 물러난 곳에 호버
ALIGN_OFFSET_UNPACK_X: float = 0.020   # 꺼내기 전 상자 옆면 앞 20 mm 에 호버

# 호버 뒤 "접촉까지 이동" 하는 양 (흡착 ON 직전 자세) — 지금은 쓰는 곳 없음
GRIP_APPROACH_PACK_Z: float = 0.020    # z 로 내려가는 양
GRIP_APPROACH_UNPACK_X: float = 0.020  # x 로 밀어 넣는 양

# approach_to_box 가 자리 위에서 x 로 "뒤로 빠져 있는" 거리
APPROACH_X_OFFSET: float = 0.015       # 15 mm 뒤

# buffer(투입 공간) 에 놓을 때 z 내리는 양
PUT_BUFFER_Z_OFFSET: float = 0.005     # 5 mm
# =================================================================


# ---------- demo 기반 (사용자 녹화 재생) ----------
def _load_demo(name: str):
    """manager/demos/<name>.npz 에서 저장된 자세 또는 궤적 로드."""
    path = DEMOS / f"{name}.npz"
    if not path.exists():
        raise NotImplementedError(
            f"{path} 가 없음. 데모 녹화 후 저장 필요.\n"
            f"저장 형식: np.savez(path, waypoints=np.ndarray[N,7])  # [rail, j1..j6]")
    z = np.load(path)
    return z["waypoints"]

def reset(robot, speed: float = 10):
    """먼저 관절(j1~j6) 을 MV_POS_DEG 로 (레일 그대로), 그 다음 레일 0 — 팔이 접힌 뒤에 레일이 움직이도록 순서대로.
    실물은 reset_real (관절) 이 끝난 뒤 아두이노 MOVE 0 (GUI 통합 제어 reset · demo.home)."""
    state = robot.state()
    cur = np.concatenate(([state.rail], state.q))     # [rail, j1..j6] 현재
    folded = np.r_[state.rail, np.radians(MV_POS_DEG)]
    robot.follow([cur, folded], speed=speed)
    robot.follow([folded, np.r_[0.0, np.radians(MV_POS_DEG)]], speed=speed)


MV_POS_DEG = np.array([87.1, 3.1, 0.0, 0.0, 5.9, 0.0])  # mv_pos 목표 관절각 [j1..j6], deg. 90° 회전 장착이라 예전 값에 J1 +90 (실물에서 다시 가르쳐 확인)
MV_POS_RAIL_MM = 100.0   # GUI mv_pos 버튼: 팔과 동시에 보낼 레일 위치 (아두이노 mm)


def mv_pos(robot, speed: float = 0.3, rail_mm: float | None = None):
    """speed 는 deg/s 가 아니라 Robot.follow 의 속도 배율 (1.0 ≈ 86 deg/s, 0.3 ≈ 26 deg/s).
    GUI 는 '팔 속도 (deg/s)' 값을 배율로 환산해 넘기므로 이 기본값을 쓰지 않는다.

    레일 이동 자세로 이동 — 관절(j1~j6) 을 MV_POS_DEG 로. rail_mm=None 이면 레일 유지, 주면 동시에 그 위치로
    (GUI 버튼은 MV_POS_RAIL_MM. 실물은 mv_pos_real + 아두이노 MOVE 를 GUI 가 동시에 보낸다).

    rail 이동 중에도 팔이 프레임·벽에 안 걸리는 "운반 자세" 역할.
    reset 과 차이: reset 은 레일도 0 으로, mv_pos 는 레일 유지.
    """
    state = robot.state()
    cur = np.concatenate(([state.rail], state.q))                    # [rail, j1..j6] 현재
    rail = state.rail if rail_mm is None else rail_mm / 1000.0
    tgt = np.r_[rail, np.radians(MV_POS_DEG)]
    robot.follow([cur, tgt], speed=speed)


REAL_MAX_SPEED_DEG_S = 150.0  # 실물 이동 허용 최대 관절 속도 (임시 상향 — 실물 검증 전)
REAL_TRACKING_TOL_DEG = 3.0  # 명령-실측 허용 오차 기본값 (run_cartesian_test 와 같은 기준)
REAL_LIMIT_SLACK_DEG = 0.5   # 출발 자세의 실측이 관절 한계를 이만큼까지 넘는 것은 한계 위로 본다
REAL_TRACKING_LAG_S = 0.25   # 허용할 추종 지연 시간 (s). 실측 지연: 50 deg/s 약 0.11 s, 상자 들고 100 deg/s J1 약 0.19 s + 여유


def _move_real(arm, goal_deg, on_feedback=None, speed_deg_s: float = 30.0, name: str = "목표"):
    """실물 PiPER 관절 6개를 goal_deg 로 보간 이동시키고 실측 각도로 도착을 확인한다.

    goal_deg: 자세 [6] 또는 경로 [n, 6]. 경로면 중간 자세는 멈추지 않고 지나가고 (램프 하나, 도착 확인은 끝에서만)
              — 자세마다 따로 부르면 5 mm 삽입처럼 짧은 구간에서 뚝뚝 끊긴다.
    speed_deg_s: 가장 많이 움직이는 관절의 최대 속도 (deg/s). 가속도도 같은 값(deg/s²)을 쓴다.
    실패/중단 시 현재 실측 자세를 유지(hold)한 뒤 예외를 다시 던진다.
    """
    speed_deg_s = float(speed_deg_s)
    if not (0 < speed_deg_s <= REAL_MAX_SPEED_DEG_S):
        raise MotionFault(f"속도는 0 초과 {REAL_MAX_SPEED_DEG_S:g} deg/s 이하여야 합니다: {speed_deg_s}")
    acceleration_deg_s2 = speed_deg_s
    period = .05   # 명령 주기 — 늘리면 목표가 한 번에 크게 뛰어 움직임이 끊긴다. 오차 여유는 REAL_TRACKING_LAG_S 로
    start = arm.ready()
    lo, hi = np.degrees(JOINT_LO), np.degrees(JOINT_HI)
    if np.all(start > lo - REAL_LIMIT_SLACK_DEG) and np.all(start < hi + REAL_LIMIT_SLACK_DEG):
        # 한계에 붙어 멈춘 팔은 실측이 한계를 0.0x° 넘기도 한다 → 한계 위에서 출발한 것으로 본다 (안 그러면 어떤 동작도 못 함)
        start = np.clip(start, lo, hi)
    pts = np.vstack([start, np.atleast_2d(np.array(goal_deg, dtype=float))])   # 경로 꼭짓점 (출발 포함)
    goal = pts[-1]
    for q in pts:
        joint_frames(q)
    cum = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(pts, axis=0)), axis=1))]  # 꼭짓점까지 누적 거리 (가장 많이 움직인 관절 기준)
    distance = float(cum[-1])

    def along(travelled):
        """누적 거리 travelled 인 경로 위 자세 (꼭짓점 사이 선형 보간)."""
        i = min(int(np.searchsorted(cum, travelled, side="right")) - 1, len(pts) - 2)
        seg = cum[i + 1] - cum[i]
        return pts[i] + (pts[i + 1] - pts[i]) * ((travelled - cum[i]) / seg if seg > 0 else 1.0)
    target = start.copy()
    remaining = distance
    velocity = 0.0
    deadline = time.monotonic() + distance / speed_deg_s + 15
    settled_since = None
    try:
        while True:
            measured = arm.read()
            now = time.monotonic()
            if now >= deadline:
                raise MotionFault(f"관절이 제한 시간 안에 {name} 자세에 도달하지 못했습니다.")
            # 팔이 막히거나 멈춘 경우를 잡는다. 펌웨어 MOVE_J 가 명령을 약간 늦게 따라오는 건 허용.
            # 팔은 명령보다 늘 조금 늦으므로 속도 × 지연시간만큼 더 허용 (10 → 5.5°, 50 → 15.5°, 100 → 28°)
            tolerance = REAL_TRACKING_TOL_DEG + speed_deg_s * REAL_TRACKING_LAG_S
            error = np.abs(measured - target)
            if np.max(error) > tolerance:
                joint = int(np.argmax(error))
                raise MotionFault(
                    f"실측 관절각이 이동 명령을 따라오지 못했습니다: J{joint + 1} 명령 {target[joint]:.2f}° / "
                    f"실측 {measured[joint]:.2f}° (오차 {error[joint]:.2f}° > {tolerance:.2f}°)")
            arm.command(target)
            if on_feedback is not None:
                on_feedback(measured)
            if remaining > 0 or np.max(np.abs(measured - goal)) > .4:
                settled_since = None
            elif settled_since is None:
                settled_since = now
            elif now - settled_since >= .2:
                return
            time.sleep(period)
            dt = min(period, time.monotonic() - now)
            velocity = min(speed_deg_s, velocity + acceleration_deg_s2 * dt,
                           math.sqrt(2 * acceleration_deg_s2 * remaining))
            remaining = max(0.0, remaining - velocity * dt)
            target = along(distance - remaining) if remaining > 0 else goal.copy()
    except BaseException:
        try:
            arm.hold()
        except Exception as error:
            print(f"현재 자세 유지 명령 실패: {error}", file=sys.stderr, flush=True)
        raise


def mv_pos_real(arm, on_feedback=None, speed_deg_s: float = 30.0):
    """실물 PiPER 관절 6개를 MV_POS_DEG 로 이동 (arm 은 이미 enable 상태여야 함)."""
    _move_real(arm, MV_POS_DEG, on_feedback, speed_deg_s, name="mv_pos")


def reset_real(arm, on_feedback=None, speed_deg_s: float = 30.0):
    """reset 의 실물 관절 부분 — MV_POS_DEG 로 이동. 레일 MOVE 0 은 호출 측(GUI)이 아두이노로 동시에 보낸다."""
    _move_real(arm, MV_POS_DEG, on_feedback, speed_deg_s, name="reset")


POWER_OFF_DEG = np.array([87.2, 65.0, -104.0, -2.0, 39.9, 0.0])  # 전원 끄기 전 휴식 자세 [j1..j6], deg (J1 +90: 90° 회전 장착)


def power_off(arm, on_feedback=None, speed_deg_s: float = 30.0):
    """실물 PiPER 를 POWER_OFF_DEG 휴식 자세로 옮긴 뒤 6축 모터 힘을 푼다.

    이동 중 오류/중단 시에는 모터를 끄지 않고 현재 자세를 유지한 채 예외를 던진다
    (공중에서 힘이 풀려 팔이 떨어지는 것을 막기 위함).
    """
    arm.enable()
    _move_real(arm, POWER_OFF_DEG, on_feedback, speed_deg_s, name="power_off")
    arm.disable()


def load_joint(name: str) -> np.ndarray:
    """joints/<name>.json (GUI 통합 제어 Get Joint 탭에서 저장) 의 관절값 [j1..j6] deg."""
    import json
    return np.array(json.loads((PROJECT_ROOT / "joints" / f"{name}.json").read_text(encoding="utf-8"))["q_deg"], float)


# approach_to_buffer 경로 [n, 6] deg — joints/approach_to_buffer.json 한 자세. Get Joint 로 다시 저장하면 바뀐다.
APPROACH_TO_BUFFER_PATH_DEG = load_joint("approach_to_buffer")[None]

# ---------- align: 손목 카메라 마커가 "저장해 둔 모습" 으로 보이는 자세를 cuRobo V2 IK 로 ----------
# 목표 모습은 GUI 키보드 모드의 Shift 로 저장한다 (modules/camera/target_marker.json — 마커 네 코너 픽셀·영상 크기·
# 그때 관절각). align 은 지금 보이는 마커와 비교해, 카메라가 마커를 그 방향·크기로 다시 보게 되는 플랜지 자세를 구한다.
# APPROACH_TO_BUFFER_PATH_DEG (joints/approach_to_buffer.json) 가 "관측 자세" — 손목 카메라에 상자 마커가 보이는 대략적인 위치면 된다.
# 실물 (align_real) 은 가르친 값만 쓴다: approach_to_buffer → 키보드 모드 Shift (마커 모습) → 컵을 마커 가운데에 대고 Ctrl+Shift (접촉 자세).
#
# 좌표계: PiPER base_link (= piper_sdk FK = URDF base_link, 서로 0.1 mm 이내로 일치 확인).
# cuRobo 로봇 설정은 URDF 로 만든다 (도구 프레임 link6 = 플랜지):
#   python -m curobo.examples.getting_started.build_robot_model \
#       --urdf modules/packing_algorithm/rig/piper/urdf/piper_description.urdf \
#       --asset-path modules/packing_algorithm/rig/piper --output modules/arm/curobo/piper.yml
CUROBO_ROBOT_YML = HERE / "curobo" / "piper.yml"
TARGET_MARKER = MODULES_DIR / "camera" / "target_marker.json"
ALIGN_SPEED_DEG_S = 40.0      # align 은 호출 측 속도와 상관없이 항상 이 관절 속도로 움직인다
IK_MAX_JUMP_DEG = 60.0        # IK 해가 기준 자세에서 이보다 크게 벗어나면 (팔꿈치 뒤집힘 등) 거부
# ↓ 실측 보정값 — 채우기 전에는 align 이 동작하지 않고 오류를 낸다 (추정값으로 움직이지 않게)
T_FLANGE_CAM = None           # 4x4, 플랜지(link6) → 손목 카메라(OpenCV: z 전방, y 아래). hand-eye 보정 결과

_IK = None


def _pose_from_sdk(xyzrpy) -> np.ndarray:
    """piper_sdk FK 한 줄 [x,y,z mm, rx,ry,rz deg] → 4x4 (R = Rz·Ry·Rx, SDK 와 같은 순서)."""
    x, y, z, rx, ry, rz = xyzrpy
    r, p, w = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = np.array([x, y, z]) / 1000.0
    return T


def flange_pose(q_deg) -> np.ndarray:
    """관절각 [deg] → base_link 기준 플랜지(link6) 4x4 [m]."""
    from piper_sdk import C_PiperForwardKinematics
    return _pose_from_sdk(C_PiperForwardKinematics().CalFK(list(np.radians(q_deg)))[-1])


def _marker_in_cam(corners, T_base_flange, size_m, K, dist) -> np.ndarray:
    """마커 네 코너 픽셀 → 카메라 기준 마커 4x4. 윗면은 위를 향한다는 사실로 평면 마커 해 두 개 중 하나를 고른다."""
    sys.path.insert(0, str(MODULES_DIR / "camera" / "using"))
    import aruco_utils as au

    up_in_cam = (T_base_flange @ T_FLANGE_CAM)[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    pose = au.estimate_pose(np.asarray(corners, float), size_m, K, dist, up_in_cam=up_in_cam)
    if pose is None:
        raise MotionFault("align: 마커 자세 추정 실패.")
    return pose.T


def align_flange_goal(T_base_flange, corners, size_m, T_base_flange_saved, corners_saved, size_saved_m, K, dist):
    """지금 플랜지 자세·마커 코너, 저장 때 플랜지 자세·마커 코너 → 마커가 저장 때처럼 보이게 되는 플랜지 4x4."""
    T_cam_marker = _marker_in_cam(corners, T_base_flange, size_m, K, dist)
    T_cam_marker_goal = _marker_in_cam(corners_saved, T_base_flange_saved, size_saved_m, K, dist)
    # 마커는 그대로: base·flange'·cam·marker_goal = base·flange·cam·marker
    return (T_base_flange @ T_FLANGE_CAM @ T_cam_marker
            @ np.linalg.inv(T_cam_marker_goal) @ np.linalg.inv(T_FLANGE_CAM))


def _rot_to_quat_wxyz(R) -> list[float]:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


def solve_ik(T_base_flange, q_ref_deg) -> np.ndarray:
    """cuRobo V2 IK: 플랜지(link6) 목표 4x4 → 관절각 [deg]. 실패하거나 q_ref 에서 크게 벗어나면 MotionFault."""
    global _IK
    import torch
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.types import GoalToolPose, Pose

    if _IK is None:   # 첫 호출 때 한 번만 만든다 (CUDA 커널 준비에 수 초 걸림)
        _IK = InverseKinematics(InverseKinematicsCfg.create(robot=str(CUROBO_ROBOT_YML), num_seeds=32))
    goal = Pose(position=torch.tensor([T_base_flange[:3, 3]], device="cuda", dtype=torch.float32),
                quaternion=torch.tensor([_rot_to_quat_wxyz(T_base_flange[:3, :3])], device="cuda",
                                        dtype=torch.float32))
    result = _IK.solve_pose(GoalToolPose.from_poses({_IK.tool_frames[0]: goal}, num_goalset=1), return_seeds=32)
    ok = result.success.detach().cpu().numpy().reshape(-1)
    solutions = np.degrees(result.js_solution.position.detach().cpu().numpy().reshape(len(ok), -1)[:, :6])[ok]
    if not len(solutions):
        raise MotionFault("align: IK 해 없음 (목표가 작업 범위 밖이거나 관절 한계).")
    # 같은 플랜지 자세에 관절 해가 여럿 → 기준 자세에 가장 가까운 것
    q_deg = solutions[np.abs(solutions - np.asarray(q_ref_deg, float)).max(axis=1).argmin()]
    jump = np.abs(q_deg - np.asarray(q_ref_deg, float))
    if jump.max() > IK_MAX_JUMP_DEG:
        raise MotionFault(f"align: IK 해가 기준 자세에서 J{int(jump.argmax()) + 1} "
                          f"{jump.max():.0f}° 벗어나 거부합니다 (다른 자세 해일 가능성).")
    return q_deg


def plan_align(frame_bgr, K, dist, q_obs_deg, marker_size_m) -> tuple[int, np.ndarray]:
    """관측 영상 + 관측 자세 → (마커 ID, 목표 관절각 [deg]). 팔은 움직이지 않는다."""
    import json
    sys.path.insert(0, str(MODULES_DIR / "camera" / "using"))
    import aruco_utils as au

    if T_FLANGE_CAM is None:
        raise MotionFault("align: skills.T_FLANGE_CAM (손목 카메라 hand-eye) 실측값을 먼저 채우세요.")
    if K is None:
        raise MotionFault("align: 손목 카메라 내부 파라미터 K 가 없습니다 (체커보드 보정 필요).")
    if not TARGET_MARKER.exists():
        raise MotionFault(f"align: 목표 마커가 없습니다 — 실물 키보드 모드에서 Shift 로 저장하세요 ({TARGET_MARKER.name}).")
    saved = json.loads(TARGET_MARKER.read_text(encoding="utf-8"))
    size_px = [frame_bgr.shape[1], frame_bgr.shape[0]]
    if saved["image_size"] != size_px:
        raise MotionFault(f"align: 영상 크기 {size_px} 가 목표 마커를 저장할 때 {saved['image_size']} 와 다릅니다.")
    found = au.detect(au.make_detector(), frame_bgr)
    if not found:
        raise MotionFault("align: 손목 카메라에 ArUco 마커가 안 보입니다 (관측 자세 확인).")
    # 상자마다 ID 가 다르므로 ID 는 맞추지 않는다 — 화면에서 가장 크게 보이는 (= 가장 가까운) 마커 하나
    marker_id, corners = max(found.items(), key=lambda kv: au.side_px(kv[1])[1])
    goal = align_flange_goal(flange_pose(q_obs_deg), corners, marker_size_m(marker_id),
                             flange_pose(saved["q_deg"]), saved["corners_px"], marker_size_m(saved["id"]), K, dist)
    return marker_id, solve_ik(goal, q_obs_deg)


def approach_to_buffer(robot, speed: float = 0.3):
    """투입 공간 위 관측 자세로 — 관절만 APPROACH_TO_BUFFER_PATH_DEG 로. 레일은 지금 위치 유지.

    speed 는 Robot.follow 배율 (mv_pos 와 같음). 상자를 잡으러 내려가는 것은 이 뒤의 align 이 한다.
    실물은 approach_to_buffer_real.
    """
    state = robot.state()
    cur = np.concatenate(([state.rail], state.q))
    path = [np.r_[state.rail, np.radians(row)] for row in APPROACH_TO_BUFFER_PATH_DEG]
    robot.follow([cur, *path], speed=speed)


def align(robot, speed: float = 0.3):
    """현재 자세에서 손목 카메라 마커가 저장해 둔 목표 모습 (방향·크기) 으로 보이는 자세로 이동. 레일은 유지.

    1) 손목 카메라로 마커 관측
    2) modules/camera/target_marker.json 의 목표 모습과 비교해 플랜지 목표 자세 계산 → cuRobo V2 IK
    3) 그 관절각으로 이동

    마커가 보이는 자세 (approach_to_buffer 의 마지막 행) 에서 호출한다. robot.camera 가 손목 카메라여야 한다.
    speed 는 무시하고 항상 ALIGN_SPEED_DEG_S 로 움직인다.
    """
    speed = ALIGN_SPEED_DEG_S / math.degrees(0.03 / 0.02)   # Robot.follow 배율: 1.0 = 0.02 s 마다 0.03 rad
    camera = getattr(robot.camera, "real", robot.camera)   # DualCamera 면 실물 쪽
    if camera is None:
        raise MotionFault("align: 손목 카메라가 없습니다 (Robot 생성 시 use_camera=True).")
    state = robot.state()
    q_obs_deg = np.degrees(state.q)    # 명령값이 아니라 실제 도착한 자세로 계산
    size = lambda marker_id: camera.marker_size_by_id.get(marker_id, camera.marker_size)
    marker_id, q_goal = plan_align(camera._grab()[0], camera.K, camera.dist, q_obs_deg, size)
    print(f"[align] 마커 ID{marker_id} · 목표 {np.round(q_goal, 1)}", flush=True)
    robot.follow([np.r_[state.rail, np.radians(q)] for q in (q_obs_deg, q_goal)], speed=speed)


# ---------- align (실물): 손목 카메라의 마커가 target_marker.json 의 코너 픽셀과 겹칠 때까지 관절을 조금씩 ----------
# 카메라 보정 (K, hand-eye) 도 IK 도 쓰지 않는다. 먼저 관절마다 ALIGN_PROBE_DEG 씩 움직여 보며
# "관절 1° → 마커 코너가 몇 px 움직이나" 를 재고, 그걸로 오차를 줄이는 쪽으로 이동 → 다시 보고 → 반복.
ALIGN_TOL_PX = 2.0          # 코너 평균 거리가 이 안이면 완료
ALIGN_MAX_ITERS = 20
ALIGN_PROBE_DEG = 1.0       # 처음에 관절마다 움직여 보는 양
ALIGN_MAX_STEP_DEG = 3.0    # 한 번에 움직이는 관절 최대 각도
ALIGN_MAX_TOTAL_DEG = 30.0  # 시작 자세에서 이보다 멀어지면 중단 (엉뚱한 쪽으로 가는 것 방지)


ALIGN_J_REUSE_DEG = 5.0     # 저장해 둔 "관절 → 픽셀" 관계는 그때 시작 자세에서 이 안일 때만 다시 쓴다


def servo_to_marker(read_q, move_to, see, target_px, limits_deg=None, cache=None) -> np.ndarray:
    """see() → 지금 마커 코너 (4,2) px. 코너가 target_px 에 겹칠 때까지 move_to(관절각 deg). 최종 관절각 반환.
    limits_deg = (하한[6], 상한[6]) 을 주면 그 안에서만 움직인다.
    cache = 파일 경로를 주면 성공했을 때의 "관절 → 픽셀" 관계를 저장하고, 다음에 같은 목표·비슷한 시작 자세면
    관절마다 움직여 보는 탐색 (7 번 이동) 을 건너뛴다. 못 맞추면 파일을 지워 다음에는 다시 탐색한다."""
    import json
    from scipy.optimize import lsq_linear

    lo, hi = (np.full(6, -np.inf), np.full(6, np.inf)) if limits_deg is None else limits_deg
    target = np.asarray(target_px, float).ravel()
    q0 = np.clip(np.asarray(read_q(), float), lo, hi)
    move_to(q0)   # 한계 밖에 걸쳐 있으면 먼저 안으로 (보통은 제자리)
    c0 = np.asarray(see(), float).ravel()
    J = None
    if cache is not None and cache.exists():
        try:
            old = json.loads(cache.read_text(encoding="utf-8"))
            if np.allclose(old["target_px"], target) and np.abs(np.asarray(old["q0_deg"]) - q0).max() <= ALIGN_J_REUSE_DEG:
                J = np.asarray(old["J"], float).reshape(8, 6)
                print("[align] 저장해 둔 관절→픽셀 관계를 다시 씀 (탐색 생략)", flush=True)
        except (OSError, ValueError, KeyError):
            pass
    if J is None:
        J = np.zeros((8, 6))
        for j in range(6):
            q = q0.copy()
            probe = ALIGN_PROBE_DEG if q[j] + ALIGN_PROBE_DEG <= hi[j] else -ALIGN_PROBE_DEG   # 상한에 붙어 있으면 반대쪽으로
            q[j] += probe
            move_to(q)
            J[:, j] = (np.asarray(see(), float).ravel() - c0) / probe
        move_to(q0)
    q, c = np.asarray(read_q(), float), np.asarray(see(), float).ravel()
    for i in range(ALIGN_MAX_ITERS):
        err = c - target
        px = float(np.mean(np.linalg.norm(err.reshape(4, 2), axis=1)))
        print(f"[align] {i}: 마커 오차 {px:.1f} px", flush=True)
        if px <= ALIGN_TOL_PX:
            if cache is not None:
                cache.write_text(json.dumps({"target_px": target.tolist(), "q0_deg": q0.tolist(), "J": J.tolist()}), encoding="utf-8")
            return q
        # 관절 한계와 한 번 이동량 안에서 오차를 가장 줄이는 dq — 한계에 걸린 관절 몫은 다른 관절이 맡는다
        dq = lsq_linear(J, -err, bounds=(np.maximum(lo - q, -ALIGN_MAX_STEP_DEG),
                                         np.minimum(hi - q, ALIGN_MAX_STEP_DEG))).x
        if np.abs(q + dq - q0).max() > ALIGN_MAX_TOTAL_DEG:
            raise MotionFault(f"align: 시작 자세에서 {ALIGN_MAX_TOTAL_DEG:g}° 넘게 벗어나 중단 (목표 마커가 너무 멀거나 다른 모습).")
        move_to(q + dq)
        q_new, c_new = np.asarray(read_q(), float), np.asarray(see(), float).ravel()
        moved = q_new - q
        if moved @ moved > 1e-6:   # 실제 움직임으로 "관절 → 픽셀" 관계를 고친다 (Broyden)
            J += np.outer(c_new - c - J @ moved, moved) / (moved @ moved)
        q, c = q_new, c_new
    if cache is not None:
        cache.unlink(missing_ok=True)
    raise MotionFault(f"align: {ALIGN_MAX_ITERS}번 안에 {ALIGN_TOL_PX:g} px 안으로 못 맞췄습니다.")


UP_IN_BASE = np.array([0.0, 0.0, -1.0])   # PiPER 는 캐리지 아래에 뒤집혀 달려 있다 → 위쪽 = base_link -z (test/align 이 쓴다)


def contact_flange_goals(T_view, T_view_saved, T_contact_saved) -> tuple[np.ndarray, np.ndarray]:
    """지금 관측 자세의 플랜지 + 가르칠 때의 관측·접촉 플랜지 (전부 base_link 4x4) → (호버, 접촉) 플랜지 목표.

    마커가 저장 때와 똑같이 보이면 플랜지와 마커의 상대 위치도 저장 때와 같다 → 가르칠 때
    "관측 → 접촉" 으로 플랜지가 움직인 만큼을 지금 자세에 그대로 얹으면 컵이 같은 곳에 닿는다 (카메라 불필요).
    호버는 접촉 자세에서 컵 축 (플랜지 +z) 반대로 ALIGN_OFFSET_PACK_Z 물러난 곳 — 마커 면이 위를 보든 옆을 보든
    옆으로 긁지 않고 면에 수직으로 들어가게.
    """
    contact = T_view @ np.linalg.inv(T_view_saved) @ T_contact_saved
    hover = contact.copy()
    hover[:3, 3] -= contact[:3, 2] * ALIGN_OFFSET_PACK_Z
    return hover, contact


class NoMarker(MotionFault):
    """align: 기다려도 손목 카메라에 (찾는) 마커가 안 보인다 — 팔은 아직 움직이지 않았다."""


def align_real(arm, on_feedback=None, speed_deg_s: float = 30.0, expect_id: int | None = None, wait_s: float = 0.0):
    """align 의 실물판 — 손목 카메라 마커가 저장해 둔 모습 (Shift, target_marker.json) 과 겹칠 때까지 이동한 뒤,
    접촉 자세 (Ctrl+Shift) 를 가르쳐 뒀으면 카메라 없이 호버 → 접촉까지 간다 (cuRobo IK).
    arm 은 이미 enable 상태여야 한다. 손목 카메라를 직접 여므로 GUI 미리보기는 호출 전에 놓아야 한다.
    speed_deg_s 는 무시하고 항상 ALIGN_SPEED_DEG_S.

    expect_id: 주면 그 ID 의 마커만 따라간다 (옆 상자 마커로 가지 않게). None 이면 가장 크게 보이는 마커.
    wait_s: 움직이기 전에 마커가 보일 때까지 기다리는 시간. 그래도 안 보이면 NoMarker.
    맞춘 마커의 ID 를 돌려준다 (manager/cycle.py 가 상자를 알아보는 데 쓴다)."""
    import json
    import cv2
    sys.path.insert(0, str(MODULES_DIR / "camera" / "using"))
    import aruco_utils as au
    import devices

    if not TARGET_MARKER.exists():
        raise MotionFault(f"align: 목표 마커가 없습니다 — 실물 키보드 모드에서 Shift 로 저장하세요 ({TARGET_MARKER.name}).")
    saved = json.loads(TARGET_MARKER.read_text(encoding="utf-8"))
    dev = devices.resolve(devices.saved_key("wrist") or "")
    capture = devices.open_capture(cv2, dev, devices.capture_size("wrist")) if dev is not None else None
    if capture is None:
        raise MotionFault("align: 손목 카메라를 열 수 없습니다 (GUI 에서 wrist 카메라 선택·USB 연결 확인).")
    detector = au.make_detector()
    target_id = [expect_id]   # None 이면 처음 본 가장 큰 마커로 정해, 이후에는 그 마커만 따라간다

    def see():
        for _ in range(4):   # 버퍼에 남은, 움직이기 전 프레임을 버린다
            ok, frame = capture.read()
        if not ok:
            raise MotionFault("align: 손목 카메라에서 프레임을 못 가져왔습니다.")
        if [frame.shape[1], frame.shape[0]] != saved["image_size"]:
            raise MotionFault(f"align: 영상 크기 {frame.shape[1]}x{frame.shape[0]} 가 목표 저장 때 {saved['image_size']} 와 다릅니다.")
        found = au.detect(detector, frame)
        if target_id[0] is None and found:
            target_id[0] = max(found, key=lambda i: au.side_px(found[i])[1])   # 가장 크게 보이는 마커
        if target_id[0] not in found:
            raise NoMarker("align: 손목 카메라에 마커가 안 보입니다." if target_id[0] is None else
                           f"align: 손목 카메라에 마커 ID{target_id[0]} 가 안 보입니다 (보이는 ID: {sorted(found)}).")
        return found[target_id[0]]

    try:
        deadline = time.monotonic() + float(wait_s)
        while True:   # 팔을 움직이기 전에 마커가 보이는지부터 (투입을 기다리는 동안 여기서 머문다)
            try:
                see()
                break
            except NoMarker:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        print(f"[align] 마커 ID{target_id[0]}", flush=True)
        try:
            q = servo_to_marker(arm.read, lambda q: _move_real(arm, q, on_feedback, ALIGN_SPEED_DEG_S, name="align"),
                                see, saved["corners_px"], (LIMITS_DEG[:, 0], LIMITS_DEG[:, 1]),
                                cache=TARGET_MARKER.with_name("align_jacobian.json"))
        except NoMarker as lost:   # 움직이기 시작한 뒤에 놓친 것은 "상자 없음" 이 아니라 오류다
            raise MotionFault(f"align: 맞추는 도중 마커를 놓쳤습니다 — {lost}") from None
    finally:
        capture.release()
    if "contact_q_deg" not in saved:
        print(f"[align] 관측 자세까지 완료 · {np.round(q, 1)} (접촉 자세가 없음 — 컵을 마커에 댄 뒤 Ctrl+Shift 로 저장)",
              flush=True)
        return target_id[0]
    hover, contact = contact_flange_goals(flange_pose(q), flange_pose(saved["q_deg"]), flange_pose(saved["contact_q_deg"]))
    q_ref = q + np.asarray(saved["contact_q_deg"], float) - np.asarray(saved["q_deg"], float)   # 가르칠 때와 비슷한 팔 모양
    print(f"[align] 관측 자세 {np.round(q, 1)} (가르친 관측 {np.round(saved['q_deg'], 1)})", flush=True)
    try:
        q_hover, q_contact = solve_ik(hover, q_ref), solve_ik(contact, q_ref)
    except MotionFault as fault:   # 어디가 안 닿는지 남긴다 (상자가 가르칠 때보다 멀거나 돌아가 있으면 여기서 걸린다)
        raise MotionFault(f"{fault} · 접촉 목표 플랜지 {np.round(contact[:3, 3] * 1000)} mm "
                          f"(가르친 접촉 {np.round(flange_pose(saved['contact_q_deg'])[:3, 3] * 1000)} mm), "
                          f"관측 자세가 가르친 값과 최대 {np.abs(q - np.asarray(saved['q_deg'], float)).max():.1f}° 다름") from None
    print(f"[align] 호버 {np.round(q_hover, 1)} · 접촉 {np.round(q_contact, 1)}", flush=True)
    _move_real(arm, q_hover, on_feedback, ALIGN_SPEED_DEG_S, name="align 호버")
    _move_real(arm, q_contact, on_feedback, ALIGN_SPEED_DEG_S, name="align 접촉")
    print(f"[align] 접촉 완료 · {np.round(q_contact, 1)}", flush=True)
    return target_id[0]


def approach_to_buffer_real(arm, on_feedback=None, speed_deg_s: float = 30.0):
    """실물 PiPER 를 APPROACH_TO_BUFFER_PATH_DEG 의 행 순서대로 이동 (arm 은 이미 enable 상태여야 함).
    각 행에 도착을 확인한 뒤 다음 행으로 간다. 레일은 움직이지 않는다."""
    for i, row in enumerate(APPROACH_TO_BUFFER_PATH_DEG, start=1):
        _move_real(arm, row, on_feedback, speed_deg_s, name=f"approach_to_buffer {i}/{len(APPROACH_TO_BUFFER_PATH_DEG)}")


PACKING_DEG = np.array([87.1, 41.0, -78.9, 0.0, 47.8, 0.0])  # packing 자세 [j1..j6], deg (J1 +90: 90° 회전 장착)


def packing(robot, speed: float = 0.3):
    """packing 자세로 이동 — 관절만 PACKING_DEG 로. 레일은 현재 위치 유지.

    speed 는 Robot.follow 배율 (mv_pos 와 같음). 실물은 packing_real 사용.
    """
    state = robot.state()
    cur = np.concatenate(([state.rail], state.q))
    tgt = np.r_[state.rail, np.radians(PACKING_DEG)]
    robot.follow([cur, tgt], speed=speed)


def packing_real(arm, on_feedback=None, speed_deg_s: float = 30.0):
    """실물 PiPER 관절 6개를 PACKING_DEG 로 이동 (arm 은 이미 enable 상태여야 함)."""
    _move_real(arm, PACKING_DEG, on_feedback, speed_deg_s, name="packing")


# ---------- 모드별 (pack / unpack) ----------
def alignment(robot, mode: str = "pack", speed: float = 0.3):
    """wrist 카메라 ArUco 를 보고 흡착 ON 직전 자세까지 IK 미세 조정 (이 뒤에 suction.grip() 호출).

    pack  — align(): 상자 윗면 마커가 저장해 둔 목표 모습으로 보이는 자세로 이동
    unpack — 상자 입구 면 마커를 흡착컵 앞 (ALIGN_OFFSET_UNPACK_X 호버 → GRIP_APPROACH_UNPACK_X 전진) 으로. 미구현
    """
    if mode == "pack":
        return align(robot, speed)
    if mode != "unpack":
        raise ValueError(f"mode 는 'pack' 또는 'unpack': {mode}")
    raise NotImplementedError("alignment(unpack) 미구현: align 은 윗면(위를 향한) 마커만 다룬다 — 옆면 마커용 목표 자세 필요")


def approach_to_box(robot, box, mode: str = "pack"):
    """자리의 yz 로 팔 자세를 맞춘 뒤 x 로 미세 이동.

    pack  — box.goal_cf 의 (y, z) 에 맞춘 뒤 +x 로 밀어 놓기
    unpack — box.current 의 (y, z) 에 맞춘 뒤 +x 로 밀어 집기 전 위치
    """
    target_cf = box.goal_cf if mode == "pack" else box.current
    raise NotImplementedError(
        f"approach_to_box({mode}) 미구현: target_cf={target_cf} 로 yz→x 순차 이동. "
        f"Stacker.ik() 또는 Sequencer 틀 재사용")


def put_to_buffer(robot, box):
    """BoxTable 의 상자 size 참고해 투입 공간에 z offset 맞춰 놓기."""
    _h = box.size[2]
    raise NotImplementedError(
        "put_to_buffer 미구현: 현재 자세에서 z 로 (h/2 + PUT_BUFFER_Z_OFFSET) 내리기")
