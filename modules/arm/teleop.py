"""키보드 조인트 조작 루프 (piper_keyboard.py 와 같은 방식) — GUI 통합 제어의 키보드 모드가 subprocess 로 돌린다.

GUI 가 stdin 으로 한 줄씩 명령을 보낸다:
  STEP <joint 1-6> <delta deg>   목표 각도 변경. 그 관절이 반대 방향으로 움직이는 중이면 그 자리에서 정지
  ZERO                           영점 자세 ZERO_DEG (J1 +90 = 예전 장착의 0°, 안쪽 +x 를 봄)
  HOLD                           모든 관절 (시뮬 레일 포함) 현재 명령 위치에서 정지
  RAIL <mm>                      시뮬 레일 목표 (rail 콜백을 준 경우만. 실물 레일은 GUI 가 아두이노로 직접 보낸다)
  RAILSTEP <delta mm>            시뮬 레일 목표를 delta 만큼 (이동 중 반대 방향이면 그 자리에서 정지)
  SPEED <deg/s>                  최대 관절 속도 변경 (가속도는 3 배)
  QUIT                           종료 (현재 자세 유지)

키 입력은 "목표 각도"만 바꾸고, 팔은 사다리꼴 속도 프로파일로 목표까지 부드럽게 따라간다.
명령이 실측보다 MAX_LEAD_DEG 이상 앞서가지 않게 붙잡아, 팔이 늦어도 오류 없이 기다린다.
상태는 "[KB] goal=... actual=..." 줄로 5 Hz 출력 (GUI 가 표시용으로 가로챈다).
"""
from __future__ import annotations

import math
import queue
import sys
import threading
import time

import numpy as np

try:
    from .arm import JOINT_HI, JOINT_LO
except ImportError:
    from arm import JOINT_HI, JOINT_LO

# 관절 한계 (deg) — 모델 한계에서 1° 여유. 단 한계가 0° 인 쪽(J2 하한, J3 상한)은 영점 자세가 가능하게 그대로
_LO, _HI = np.degrees(JOINT_LO), np.degrees(JOINT_HI)
LIMITS_DEG = np.c_[np.where(_LO < 0, _LO + 1.0, _LO), np.where(_HI > 0, _HI - 1.0, _HI)]
LOOP_DT = 0.02          # 명령 주기 (s)
ZERO_DEG = np.array([90.0, 0, 0, 0, 0, 0])   # 90° 회전 장착: J1 +90 이어야 예전 영점처럼 안쪽 (+x) 을 본다
RAIL_RANGE_MM = (0.0, 1000.0)   # 시뮬 레일 (모델 rail 슬라이더 0 ~ 1 m)
RAIL_SPEED_MM_S, RAIL_ACC_MM_S2 = 300.0, 200.0   # 아두이노 기본 프로파일과 같게
MAX_LEAD_DEG = 10.0     # 보간 명령이 실측보다 앞설 수 있는 최대 각도
STATUS_PERIOD = 0.2


def step_toward(pos, vel, goal, vmax, acc, dt):
    """가감속 제한으로 pos 를 goal 쪽으로 dt 만큼 전진. (pos, vel) 반환 (piper_keyboard.step_toward 와 같음)."""
    err = goal - pos
    v_des = math.copysign(min(vmax, math.sqrt(2 * acc * abs(err))), err)
    dv = max(-acc * dt, min(acc * dt, v_des - vel))
    vel += dv
    nxt = pos + vel * dt
    if abs(err) < 0.002 and abs(vel) < acc * dt * 2 or (goal - nxt) * err < 0:
        return goal, 0.0
    return nxt, vel


def _stdin_lines():
    q: queue.Queue = queue.Queue()

    def reader():
        for line in sys.stdin:
            q.put(line.strip())
        q.put("QUIT")   # GUI 쪽 파이프가 닫힘

    threading.Thread(target=reader, daemon=True).start()
    return q


def run(read_deg, command_deg, on_feedback=None, speed_deg_s: float = 30.0, on_speed=None, rail=None):
    """키보드 조작 루프. read_deg() → 실측 [j1..j6] deg, command_deg(q) → 명령 전송.
    rail = (read_mm, command_mm) 를 주면 RAIL/RAILSTEP 으로 시뮬 레일도 같은 루프에서 움직인다."""
    vmax = float(speed_deg_s)
    acc = 3 * vmax
    actual = np.asarray(read_deg(), dtype=float)
    goal = np.clip(actual, LIMITS_DEG[:, 0], LIMITS_DEG[:, 1])   # 현재 자세가 목표 → enable 직후 튀지 않음
    cmd = actual.copy()
    vel = np.zeros(6)
    rail_cmd = rail_goal = float(rail[0]()) if rail else 0.0
    rail_vel = 0.0
    commands = _stdin_lines()
    next_tick = time.monotonic()
    next_status = 0.0
    print("[키보드] 팔 조작 시작 · 현재 자세 유지", flush=True)
    while True:
        while True:
            try:
                line = commands.get_nowait()
            except queue.Empty:
                break
            parts = line.split()
            if not parts:
                continue
            op = parts[0].upper()
            if op == "QUIT":
                print("[키보드] 팔 조작 종료 · 현재 자세 유지", flush=True)
                return
            if op == "STEP" and len(parts) == 3:
                i, delta = int(parts[1]) - 1, float(parts[2])
                if not 0 <= i < 6:
                    continue
                if vel[i] != 0.0 and math.copysign(1, delta) != math.copysign(1, vel[i]):
                    goal[i] = cmd[i]
                    vel[i] = 0.0          # 반대 방향 키 → 그 자리에서 정지
                else:
                    goal[i] = float(np.clip(goal[i] + delta, *LIMITS_DEG[i]))
            elif op == "ZERO":
                goal[:] = np.clip(ZERO_DEG, LIMITS_DEG[:, 0], LIMITS_DEG[:, 1])
            elif op == "HOLD":
                goal[:] = cmd
                vel[:] = 0.0
                rail_goal, rail_vel = rail_cmd, 0.0
            elif op in ("RAIL", "RAILSTEP") and rail and len(parts) == 2:
                v = float(parts[1])
                if op == "RAILSTEP" and rail_vel and math.copysign(1, v) != math.copysign(1, rail_vel):
                    rail_goal, rail_vel = rail_cmd, 0.0   # 반대 방향 → 그 자리에서 정지
                else:
                    rail_goal = float(np.clip(v + (rail_goal if op == "RAILSTEP" else 0.0), *RAIL_RANGE_MM))
            elif op == "SPEED" and len(parts) == 2:
                vmax = float(parts[1])
                acc = 3 * vmax
                if on_speed is not None:
                    on_speed(vmax)

        actual = np.asarray(read_deg(), dtype=float)
        for i in range(6):
            cmd[i], vel[i] = step_toward(cmd[i], vel[i], goal[i], vmax, acc, LOOP_DT)
            lead = cmd[i] - actual[i]
            if abs(lead) > MAX_LEAD_DEG:   # 팔이 못 따라오면 명령을 붙잡아 둔다
                cmd[i] = actual[i] + math.copysign(MAX_LEAD_DEG, lead)
        if rail:
            rail_cmd, rail_vel = step_toward(rail_cmd, rail_vel, rail_goal, RAIL_SPEED_MM_S, RAIL_ACC_MM_S2, LOOP_DT)
            rail[1](rail_cmd)
        command_deg(cmd.copy())
        if on_feedback is not None:
            on_feedback(actual)

        now = time.monotonic()
        if now >= next_status:
            next_status = now + STATUS_PERIOD
            print("[KB] goal=" + ",".join(f"{v:.1f}" for v in goal)
                  + " actual=" + ",".join(f"{v:.1f}" for v in actual)
                  + (f" rail={rail_cmd:.1f}" if rail else ""), flush=True)
        next_tick += LOOP_DT
        delay = next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_tick = time.monotonic()
