"""면 도달 실험 공통: 치수, 목표 자세, numpy FK (piper_sdk 와 같은 수정 DH), 벽 안쪽 검사.

좌표계 = "캐리지 프레임": x 레일 방향(안쪽 +), y 월드 −y, z 아래. PiPER 는 이 프레임에서 z 축으로 MOUNT_YAW_DEG 돌려 달려 있다
(단자(base −x) 가 오른쪽 벽(월드 −y) 을 봄 → base +x = 월드 +y). 회전축이 J1 축이라 fk 의 J1 오프셋 하나로 반영한다:
이 파일의 q 는 실물 관절각 그대로이고, 캐리지 프레임 자세 = piper_sdk FK 를 Rz(MOUNT_YAW_DEG) 로 돌린 것. 치수·벽·공구축은 그대로다."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "modules" / "arm"))
import skills                                    # noqa: E402  (torch 보다 먼저: TORCHDYNAMO_DISABLE)
from arm import JOINT_HI, JOINT_LO               # noqa: E402  rad

HERE = Path(__file__).resolve().parent

# ---- 치수 (mm). 출처: modules/packing_algorithm/GUIDE_motion.md, transform.md — 설계·모델 값
Y_HALF = 240            # 적재 구역 폭 480, 베이스가 가운데 (월드 y 0.28, 구역 y 0.04 ~ 0.52)
FLOOR_DOWN = 620        # 베이스 장착면에서 바닥판까지 (아래로)
ZONE_H = 568            # 적재 높이. 구역 윗면은 장착면 52 mm 아래
TOOL_LEN = 160          # 플랜지 → 흡착컵 접촉면 (플랜지 +z)
BASE_X0, RAIL_MM = 210, (0, 1000)     # 레일 0 의 베이스 월드 X, 레일 범위
ZONE_X = (41, 1241)     # 적재 구역 월드 X (입구 ~ 안쪽 끝)
R_ARM = 40              # 벽 검사에서 팔꿈치·손목·플랜지를 이 반지름의 구로 본다 (근사)
WALL_SLACK = 2          # 벽 검사 여유. 공구 +x 면 플랜지 y·z = 접촉점 y·z 라, 벽에서 40 mm 인 칸이 딱 경계에 걸린다

STEP = 20
YS = np.arange(-Y_HALF, Y_HALF + 1, STEP)                         # 베이스 y (= 월드 -y)
HS = np.sort(np.r_[np.arange(0, ZONE_H, STEP), 50, ZONE_H])       # 바닥판 위 높이 (50 = 바닥에 놓인 100 mm 상자의 중심)
ROLLS = (0, 90, 180, 270)

TOOLS = {  # 공구축 (플랜지 +z) 방향 → roll 0 의 플랜지 회전 (열 = 플랜지 x, y, z 축, 베이스 좌표)
    "x+": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),    # 안쪽 (+x) 을 본다: y-z 단면에 수직
    "down": np.eye(3),                                            # 아래 (베이스 +z) 를 본다
}


def flange_goals(tool: str, offset_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """→ (목표 플랜지 4x4 [n, 4, 4] m, 색인 [n, 3] = (iy, ih, iroll)). 접촉점 = 베이스에서 x 로 offset 인 y-z 면 위."""
    R0 = TOOLS[tool]
    Ts, idx = [], []
    for iy, y in enumerate(YS):
        for ih, h in enumerate(HS):
            contact = np.array([offset_mm, y, FLOOR_DOWN - h]) / 1000.0
            for ir, roll in enumerate(ROLLS):
                c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
                T = np.eye(4)
                T[:3, :3] = R0 @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                T[:3, 3] = contact - T[:3, 2] * TOOL_LEN / 1000.0
                Ts.append(T)
                idx.append((iy, ih, ir))
    return np.array(Ts), np.array(idx)


# ---- numpy FK: piper_sdk C_PiperForwardKinematics(dh_is_offset=1) 와 같은 수정 DH
_A = np.array([0, 0, 285.03, -21.98, 0, 0]) / 1000.0
_ALPHA = np.array([0, -np.pi / 2, 0, np.pi / 2, -np.pi / 2, np.pi / 2])
MOUNT_YAW_DEG = -90     # 캐리지 프레임에서 본 PiPER base 의 z 회전. 0 이면 base +x = 레일 방향 (예전 장착)
_THETA0 = np.array([np.radians(MOUNT_YAW_DEG), -np.pi * 172.22 / 180, -102.78 / 180 * np.pi, 0, 0, 0])
_D = np.array([123, 0, 0, 250.75, 0, 91]) / 1000.0


def fk(q_rad: np.ndarray) -> np.ndarray:
    """관절각 [n, 6] rad → 링크 프레임 1..6 의 4x4 [n, 6, 4, 4] (베이스 기준, m). [:, 5] = 플랜지."""
    q = np.atleast_2d(q_rad)
    out = np.empty((len(q), 6, 4, 4))
    T = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    for i in range(6):
        th = q[:, i] + _THETA0[i]
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(_ALPHA[i]), np.sin(_ALPHA[i])
        M = np.zeros((len(q), 4, 4))
        M[:, 0, 0], M[:, 0, 1], M[:, 0, 3] = ct, -st, _A[i]
        M[:, 1, 0], M[:, 1, 1], M[:, 1, 2], M[:, 1, 3] = st * ca, ct * ca, -sa, -sa * _D[i]
        M[:, 2, 0], M[:, 2, 1], M[:, 2, 2], M[:, 2, 3] = st * sa, ct * sa, ca, ca * _D[i]
        M[:, 3, 3] = 1
        T = T @ M
        out[:, i] = T
    return out


def pose_error(F: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """플랜지 [n,4,4] 와 목표 [n,4,4] 의 차이 → (위치 mm, 방향 deg)."""
    cos = (np.einsum("nij,nij->n", F[:, :3, :3], T[:, :3, :3]) - 1) / 2
    return np.linalg.norm(F[:, :3, 3] - T[:, :3, 3], axis=1) * 1000, np.degrees(np.arccos(np.clip(cos, -1, 1)))


def inside_walls(links: np.ndarray) -> np.ndarray:
    """팔꿈치 (프레임 3), 손목 (4), 플랜지 (6) 를 반지름 R_ARM 구로 보고 옆벽·바닥·장착면 안쪽인지 [n] bool.
    세 점을 잇는 캡슐은 양 끝 구가 안쪽이면 안쪽이다 (볼록 영역). 흡착컵·든 상자·쌓인 상자는 보지 않는다."""
    p = links[:, [2, 3, 5]][:, :, :3, 3] * 1000          # [n, 3, xyz] mm
    r = R_ARM - WALL_SLACK
    return ((np.abs(p[..., 1]) <= Y_HALF - r) & (p[..., 2] <= FLOOR_DOWN - r) & (p[..., 2] >= r)).all(axis=1)


def check_fk_against_sdk(n=300, seed=0) -> float:
    """numpy FK 와 piper_sdk FK (base_link 기준 → Rz(MOUNT_YAW_DEG) 로 캐리지 프레임) 의 플랜지 차이 최댓값 [mm / deg]."""
    from piper_sdk import C_PiperForwardKinematics
    sdk, rng = C_PiperForwardKinematics(), np.random.default_rng(seed)
    q = rng.uniform(JOINT_LO, JOINT_HI, size=(n, 6))
    mine = fk(q)[:, 5]
    c, s_ = np.cos(np.radians(MOUNT_YAW_DEG)), np.sin(np.radians(MOUNT_YAW_DEG))
    Rm = np.array([[c, -s_, 0, 0], [s_, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    worst = 0.0
    for qi, Ti in zip(q, mine):
        P = Rm @ skills._pose_from_sdk(sdk.CalFK(list(qi))[-1])
        worst = max(worst, np.linalg.norm(P[:3, 3] - Ti[:3, 3]) * 1000,
                    np.degrees(np.arccos(np.clip((np.trace(P[:3, :3].T @ Ti[:3, :3]) - 1) / 2, -1, 1))) )
    return worst
