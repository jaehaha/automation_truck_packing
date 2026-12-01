"""align 자체 검사 — 팔·카메라·cuRobo 없이 돈다:  python modules/arm/test_align.py

플랜지 자세 B 에서 Shift 로 목표 마커를 저장 (GUI 핸들러 그대로) → 다른 자세 A 에서 찍은 영상으로 plan_align
→ IK 에 넘어가는 플랜지 목표가 B 인지 확인한다. 마커는 합성 영상에 그려 실제 검출기를 거친다.
"""
import queue
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "modules" / "arm"), str(ROOT / "modules" / "camera" / "using")]
import aruco_utils as au    # noqa: E402
import skills               # noqa: E402
import gui                  # noqa: E402

W, H, SIZE, MARKER_ID = 1280, 720, 0.07, 7
K = np.array([[900.0, 0, W / 2], [0, 900, H / 2], [0, 0, 1]])
DIST = np.zeros(5)


def T(rvec, t):
    M = np.eye(4)
    M[:3, :3] = cv2.Rodrigues(np.array(rvec, float))[0]
    M[:3, 3] = t
    return M


skills.T_FLANGE_CAM = T([0.05, -0.1, 0.3], [0.03, -0.02, 0.05])                  # 임의의 hand-eye
MARKER = T([0, 0, 0.4], [0.35, 0.05, 0.10])                                      # 상자 윗면 마커 (z 위)
DOWN = T([np.pi, 0, 0], [0, 0, 0])                                               # 플랜지가 아래를 봄
A = T([0, 0, 0], [0.33, 0.00, 0.45]) @ DOWN @ T([0.1, 0.05, 0.2], [0, 0, 0])     # 지금 (관측 자세)
B = T([0, 0, 0], [0.36, 0.06, 0.42]) @ DOWN @ T([-0.05, 0.08, -0.3], [0, 0, 0])  # 목표를 저장한 자세
Q_A, Q_B = np.full(6, 1.0), np.full(6, 2.0)                                      # 관절각은 FK 대역 구분용


def render(flange):
    """flange 자세의 손목 카메라가 보는 영상 (흰 종이 위 마커)."""
    cam_marker = np.linalg.inv(flange @ skills.T_FLANGE_CAM) @ MARKER
    side = SIZE * 1.5 / 2                                                        # 검출에 필요한 흰 여백 포함
    sheet = np.array([[-side, side, 0], [side, side, 0], [side, -side, 0], [-side, -side, 0]])
    px, _ = cv2.projectPoints(sheet, cv2.Rodrigues(cam_marker[:3, :3])[0], cam_marker[:3, 3], K, DIST)
    tile = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(au.DICTIONARY, MARKER_ID, 400),
                              100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    src = np.float32([[0, 0], [600, 0], [600, 600], [0, 600]])
    gray = cv2.warpPerspective(tile, cv2.getPerspectiveTransform(src, np.float32(px.reshape(4, 2))), (W, H),
                               borderValue=128)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def main():
    target = Path(tempfile.mkdtemp()) / "target_marker.json"   # 실제 modules/camera/target_marker.json 은 건드리지 않는다
    skills.TARGET_MARKER = target
    skills.flange_pose = lambda q: B if np.allclose(q, Q_B) else A
    goals = []
    skills.solve_ik = lambda goal, q_ref: goals.append(goal) or np.zeros(6)

    # Shift (자세 B): GUI 캡처 스레드가 올려 둔 검출 결과를 그대로 저장
    found = au.detect(au.make_detector(), render(B))
    assert list(found) == [MARKER_ID], found
    screen = SimpleNamespace(_kb_real=True, _kb_actual=list(Q_B), log_q=queue.Queue(), KB_TARGET_MARKER=target,
                             nav=SimpleNamespace(camera_markers={"wrist": (found, W, H, time.monotonic())}))
    gui.IntegratedDevScreen._kb_save_target_marker(screen)
    assert target.exists(), screen.log_q.get_nowait()

    # align (자세 A)
    marker_id, _q = skills.plan_align(render(A), K, DIST, Q_A, lambda _id: SIZE)
    assert marker_id == MARKER_ID
    error_mm = np.abs(goals[0][:3, 3] - B[:3, 3]).max() * 1000
    error_deg = np.degrees(np.arccos(np.clip((np.trace(goals[0][:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))
    assert error_mm < 5 and error_deg < 1   # 합성 영상 코너 검출 오차 포함, (error_mm, error_deg)

    # 저장 때와 영상 크기가 다르면 거부
    try:
        skills.plan_align(np.zeros((480, 640, 3), np.uint8), K, DIST, Q_A, lambda _id: SIZE)
    except skills.MotionFault:
        pass
    else:
        raise AssertionError("영상 크기 불일치를 거부하지 않음")
    print(f"align ok · 위치 오차 {error_mm:.2f} mm · 회전 오차 {error_deg:.2f}°")


def test_servo():
    """실물 align (servo_to_marker): 가짜 팔·카메라로, 목표에서 몇 도 벗어난 자세에서 시작해 목표 코너로 돌아오는지."""
    def corners(q):   # 관절각 → 손목 카메라에 보이는 마커 코너 (가짜 FK: 관절마다 다른 축으로 조금씩)
        flange = A @ T(np.radians(q[3:6]) + np.radians(q[:3]) * [0.5, -0.3, 0.2], np.asarray(q[:3]) * 0.003)
        cm = np.linalg.inv(flange @ skills.T_FLANGE_CAM) @ MARKER
        px, _ = cv2.projectPoints(au.marker_object_points(SIZE), cv2.Rodrigues(cm[:3, :3])[0], cm[:3, 3], K, DIST)
        return px.reshape(4, 2)

    state = {"q": np.array([3.0, -2.0, 4.0, 2.0, -3.0, 5.0])}
    q = skills.servo_to_marker(lambda: state["q"].copy(), lambda q: state.update(q=np.asarray(q, float)),
                               lambda: corners(state["q"]), corners(np.zeros(6)))
    error_px = np.linalg.norm(corners(q) - corners(np.zeros(6)), axis=1).mean()
    assert error_px <= skills.ALIGN_TOL_PX, error_px
    print(f"servo ok · 코너 오차 {error_px:.2f} px")

    # 관절 한계: 시작 자세가 한계에 붙어 있어도 (J2 하한, J5 상한) 한계 밖 명령은 나가지 않는다
    lo, hi = np.full(6, -30.0), np.full(6, 30.0)
    lo[1], hi[4] = -2.0, -3.0
    state = {"q": np.array([3.0, -2.0, 4.0, 2.0, -3.0, 5.0])}

    def move_to(q):
        assert np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9), q
        state.update(q=np.asarray(q, float))

    try:
        skills.servo_to_marker(lambda: state["q"].copy(), move_to, lambda: corners(state["q"]), corners(np.zeros(6)), (lo, hi))
    except skills.MotionFault:
        pass   # 한계 때문에 못 맞추는 것은 괜찮다 — 한계를 넘지만 않으면 된다
    print("servo limits ok")


def test_contact():
    """접촉 단계: 관측·접촉 자세를 가르친 뒤 상자를 옮기면, 새 관측 자세에서 계산한 접촉 목표도 상자를 따라가는지.
    실제 piper_sdk FK 와 cuRobo IK 를 쓴다 (GPU 필요). Ctrl+Shift 저장 핸들러도 거친다."""
    import importlib
    import json
    real = importlib.reload(skills)                      # main() 이 바꿔 둔 flange_pose / solve_ik 를 원래대로
    q_view, q_contact = [0.2, 70.0, -70.0, -1.0, -40.0, 0.0], [0.2, 85.0, -75.0, -1.0, -35.0, 0.0]   # 플랜지가 J1 축에서 25~34 cm
    target = Path(tempfile.mkdtemp()) / "target_marker.json"
    target.write_text(json.dumps({"id": 0, "corners_px": [], "image_size": [W, H], "q_deg": q_view}))
    screen = SimpleNamespace(_kb_real=True, _kb_actual=q_contact, log_q=queue.Queue(), KB_TARGET_MARKER=target)
    gui.IntegratedDevScreen._kb_save_contact_pose(screen)
    saved = json.loads(target.read_text())
    assert saved["contact_q_deg"] == q_contact and saved["q_deg"] == q_view, saved

    moved = T([0, 0, np.radians(10)], [0.02, 0.03, -0.01])                  # 상자가 옮겨진 만큼 (base_link 기준)
    q_now = real.solve_ik(moved @ real.flange_pose(q_view), q_view)         # servo 가 도착한 관측 자세
    hover, contact = real.contact_flange_goals(real.flange_pose(q_now), real.flange_pose(saved["q_deg"]),
                                               real.flange_pose(saved["contact_q_deg"]))
    want = moved @ real.flange_pose(q_contact)
    error_mm = np.abs(contact[:3, 3] - want[:3, 3]).max() * 1000
    assert error_mm < 1 and np.allclose(contact[:3, :3], want[:3, :3], atol=2e-3), error_mm
    assert np.allclose(hover[:3, 3] - contact[:3, 3], real.UP_IN_BASE * real.ALIGN_OFFSET_PACK_Z)
    q_ref = q_now + np.array(q_contact) - np.array(q_view)
    for goal in (hover, contact):                                            # 두 목표 모두 가르친 팔 모양 근처에서 풀린다
        reached = real.flange_pose(real.solve_ik(goal, q_ref))
        assert np.abs(reached[:3, 3] - goal[:3, 3]).max() < 1e-3
    print(f"contact ok · 접촉 목표 오차 {error_mm:.2f} mm")


if __name__ == "__main__":
    main()
    test_servo()
    test_contact()
