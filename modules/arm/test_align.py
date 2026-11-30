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
sys.path[:0] = [str(ROOT), str(ROOT / "modules" / "arm"), str(ROOT / "modules" / "camera")]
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


if __name__ == "__main__":
    main()
