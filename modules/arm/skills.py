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
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .arm import MotionFault, joint_frames
else:
    from arm import MotionFault, joint_frames

HERE = Path(__file__).resolve().parent              # modules/arm/
MODULES_DIR = HERE.parent                           # modules/
PROJECT_ROOT = MODULES_DIR.parent                   # 프로젝트 루트
DEMOS = PROJECT_ROOT / "manager" / "demos"

sys.path.insert(0, str(MODULES_DIR / "transform"))
import transform as cf                              # noqa: E402

# ===== 사용자 보정값 (실측·녹화로 채워 넣기) — 전부 CF 기준 m =====

# alignment 가 마커 중심으로부터 "맞춰야 하는" offset (호버 위치)
ALIGN_OFFSET_PACK_Z: float = 0.020     # 집기 전 상자 윗면 위 20 mm 에 호버
ALIGN_OFFSET_UNPACK_X: float = 0.020   # 꺼내기 전 상자 옆면 앞 20 mm 에 호버

# alignment 가 호버 뒤 "접촉까지 이동" 하는 양 (흡착 ON 직전 자세)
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
    """레일은 0 으로, 관절(j1~j6) 은 MV_POS_DEG 로 동시에 복귀.

    robot.follow 가 매 보간 step 에서 `rail.command(x)` + `arm.command(q)` 를 함께 호출해
    레일과 관절이 같은 시간 동안 선형으로 목표까지 이동한다.
    실물은 reset_real (관절) + 아두이노 MOVE 0 (레일, GUI 가 전송) 으로 나눠 동시에 구동.
    """
    state = robot.state()
    cur = np.concatenate(([state.rail], state.q))     # [rail, j1..j6] 현재
    tgt = np.r_[0.0, np.radians(MV_POS_DEG)]           # 레일 0, 관절 MV_POS_DEG
    robot.follow([cur, tgt], speed=speed)


MV_POS_DEG = np.array([-2.9, 3.1, 0.0, 0.0, 5.9, 0.0])  # mv_pos 목표 관절각 [j1..j6], deg


def mv_pos(robot, speed: float = 0.3):
    """speed 는 deg/s 가 아니라 Robot.follow 의 속도 배율 (1.0 ≈ 86 deg/s, 0.3 ≈ 26 deg/s).
    GUI 는 '팔 속도 (deg/s)' 값을 배율로 환산해 넘기므로 이 기본값을 쓰지 않는다.

    레일 이동 자세로 이동 — 관절(j1~j6) 만 MV_POS_DEG 로. 레일은 현재 위치 유지.

    rail 이동 중에도 팔이 프레임·벽에 안 걸리는 "운반 자세" 역할.
    reset 과 차이: reset 은 레일도 0 으로, mv_pos 는 레일 유지.
    """
    state = robot.state()
    cur = np.concatenate(([state.rail], state.q))                    # [rail, j1..j6] 현재
    tgt = np.r_[state.rail, np.radians(MV_POS_DEG)]                  # 레일 유지, 관절 MV_POS_DEG
    robot.follow([cur, tgt], speed=speed)


REAL_MAX_SPEED_DEG_S = 100.0  # 실물 이동 허용 최대 관절 속도 (임시 상향 — 실물 검증 전)
REAL_TRACKING_TOL_DEG = 3.0  # 명령-실측 허용 오차 기본값 (run_cartesian_test 와 같은 기준)
REAL_TRACKING_LAG_S = 0.15   # 허용할 추종 지연 시간 (s). 50 deg/s 실측 지연 약 0.11 s + 여유


def _move_real(arm, goal_deg, on_feedback=None, speed_deg_s: float = 30.0, name: str = "목표"):
    """실물 PiPER 관절 6개를 goal_deg 로 보간 이동시키고 실측 각도로 도착을 확인한다.

    speed_deg_s: 가장 많이 움직이는 관절의 최대 속도 (deg/s). 가속도도 같은 값(deg/s²)을 쓴다.
    실패/중단 시 현재 실측 자세를 유지(hold)한 뒤 예외를 다시 던진다.
    """
    speed_deg_s = float(speed_deg_s)
    if not (0 < speed_deg_s <= REAL_MAX_SPEED_DEG_S):
        raise MotionFault(f"속도는 0 초과 {REAL_MAX_SPEED_DEG_S:g} deg/s 이하여야 합니다: {speed_deg_s}")
    acceleration_deg_s2 = speed_deg_s
    period = .05   # 명령 주기 — 늘리면 목표가 한 번에 크게 뛰어 움직임이 끊긴다. 오차 여유는 REAL_TRACKING_LAG_S 로
    start = arm.ready()
    goal = np.array(goal_deg, dtype=float)
    joint_frames(start)
    joint_frames(goal)
    distance = float(np.max(np.abs(start - goal)))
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
            # 팔은 명령보다 늘 조금 늦으므로 속도 × 지연시간만큼 더 허용 (10 → 4.5°, 50 → 10.5°, 100 → 18°)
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
            target = goal + (start - goal) * (remaining / distance) if remaining > 0 else goal.copy()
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


POWER_OFF_DEG = np.array([-2.8, 65.0, -104.0, -2.0, 39.9, 0.0])  # 전원 끄기 전 휴식 자세 [j1..j6], deg


def power_off(arm, on_feedback=None, speed_deg_s: float = 30.0):
    """실물 PiPER 를 POWER_OFF_DEG 휴식 자세로 옮긴 뒤 6축 모터 힘을 푼다.

    이동 중 오류/중단 시에는 모터를 끄지 않고 현재 자세를 유지한 채 예외를 던진다
    (공중에서 힘이 풀려 팔이 떨어지는 것을 막기 위함).
    """
    arm.enable()
    _move_real(arm, POWER_OFF_DEG, on_feedback, speed_deg_s, name="power_off")
    arm.disable()


APPROACH_TO_BUFFER_DEG = np.array([0.0, 0.0, -15.9, -0.9, -69.0, 0.0])  # record.md "물체 잡는 위치" [j1..j6], deg
# 0.0, 0.0, -15.1, -1.0, -69.0, 0.0
APPROACH_TO_BUFFER_FINAL_DEG = np.array([0.0, 0.0, -17.8, -0.9, -69.0, 0.0])  # APPROACH_TO_BUFFER_DEG 다음 최종 자세 [j1..j6], deg

def approach_to_buffer(robot, speed: float = 0.3):
    """투입 공간(물체 잡는 위치)으로 이동 — 관절만 APPROACH_TO_BUFFER_DEG → APPROACH_TO_BUFFER_FINAL_DEG 순서로.
    레일은 현재 위치 유지.

    speed 는 Robot.follow 배율 (mv_pos 와 같음). 실물은 approach_to_buffer_real 사용.
    """
    state = robot.state()
    cur = np.concatenate(([state.rail], state.q))
    tgt = np.r_[state.rail, np.radians(APPROACH_TO_BUFFER_DEG)]
    final = np.r_[state.rail, np.radians(APPROACH_TO_BUFFER_FINAL_DEG)]
    robot.follow([cur, tgt, final], speed=speed)


def approach_to_buffer_real(arm, on_feedback=None, speed_deg_s: float = 30.0):
    """실물 PiPER 관절 6개를 APPROACH_TO_BUFFER_DEG → APPROACH_TO_BUFFER_FINAL_DEG 순서로 이동
    (arm 은 이미 enable 상태여야 함). 첫 자세에 도착을 확인한 뒤 다음 자세로 간다."""
    _move_real(arm, APPROACH_TO_BUFFER_DEG, on_feedback, speed_deg_s, name="approach_to_buffer")
    _move_real(arm, APPROACH_TO_BUFFER_FINAL_DEG, on_feedback, speed_deg_s, name="approach_to_buffer_final")


PACKING_DEG = np.array([-2.9, 41.0, -78.9, 0.0, 47.8, 0.0])  # packing 자세 [j1..j6], deg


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
def alignment(robot, mode: str = "pack"):
    """wrist 카메라 ArUco 를 보고 흡착 ON 직전 자세까지 IK 미세 조정.

    1) ALIGN_OFFSET 위치로 호버 (상자 면에서 조금 떨어진 안전 지점)
    2) GRIP_APPROACH 거리만큼 접근해 상자 면에 접촉 (이 뒤에 suction.grip() 호출)

    pack  — 상자 윗면 마커를 흡착컵 아래 (ALIGN_OFFSET_PACK_Z 호버 → GRIP_APPROACH_PACK_Z 하강) 으로
    unpack — 상자 입구 면 마커를 흡착컵 앞 (ALIGN_OFFSET_UNPACK_X 호버 → GRIP_APPROACH_UNPACK_X 전진) 으로
    """
    markers = robot.camera.markers() if robot.camera else []
    if not markers:
        raise RuntimeError(f"alignment({mode}): ArUco 마커 못 봄")
    _mid, xyz_cf, yaw = markers[0]
    if mode == "pack":
        hover_cf   = xyz_cf + np.array([0.0, 0.0, ALIGN_OFFSET_PACK_Z])
        contact_cf = hover_cf - np.array([0.0, 0.0, GRIP_APPROACH_PACK_Z])
    elif mode == "unpack":
        hover_cf   = xyz_cf + np.array([-ALIGN_OFFSET_UNPACK_X, 0.0, 0.0])
        contact_cf = hover_cf + np.array([ GRIP_APPROACH_UNPACK_X, 0.0, 0.0])
    else:
        raise ValueError(f"mode 는 'pack' 또는 'unpack': {mode}")
    raise NotImplementedError(
        f"alignment({mode}) 미구현: hover={hover_cf} → contact={contact_cf} 에 대한 IK + follow 필요. "
        f"RealArm + modules/arm/stacking.py Stacker.ik() 연결")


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
