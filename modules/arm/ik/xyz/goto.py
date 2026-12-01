"""월드 좌표 (X, Y, Z) [mm] 만 넣으면 5제약 IK → 레일 위치 역산 → 시뮬에서 이동. 접촉면(흡착컵 tcp)이 그 점에 +x 를 보고 닿는다.

    MUJOCO_GL=egl ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/xyz/goto.py 1095 130 90 [X Y Z ...]   → goto.mp4
    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/xyz/goto.py --view 1095 130 90                     → MuJoCo 뷰어
    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/xyz/goto.py --view                                  → 뷰어 + 슬라이더 패널 (X/Y/Z 드래그, 이동 버튼)

점마다: planner.plan (lookup seed → 5제약 재풀이 → s = X − 0.21 − tcp_x(q) → 접촉면 −40 mm 에서 5 mm 씩 이어 풀어 삽입 경로)
→ 지금 자세에서 (s, pre-place) 로 관절 보간 (경로 계획 아님) → 레일 고정 삽입. 상자는 들지 않는다 (tcp 점 이동만).
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
import demo                                   # noqa: E402  Show, 상수 (demo 가 planner/stacking 경로를 잡는다)
import planner                                # noqa: E402  5제약 IK → s, 삽입 경로

demo.HERE, demo.VIDEO = HERE, "goto.mp4"       # Show 가 영상·프레임을 이 폴더에 쓰게 한다


def plan(X, Y, Z, log):
    """월드 [m] → (s [m], [q_pre, …, q_goal] rad) 또는 None. planner.plan (모델값 calib, tcp 는 모델에서 읽은 값)."""
    p = planner.plan(X * 1000, Y * 1000, Z * 1000, dict(planner.SIM_CALIB, tcp_mm=demo.TCP_Z * 1000), log)
    return None if p is None else (p[0] / 1000.0, list(np.radians(p[1])))


def goto(sh, X, Y, Z, log):
    """월드 [m]. → 도착했는가."""
    log.append(f"\n목표 X {X*1000:.0f} Y {Y*1000:.0f} Z {Z*1000:.0f} mm")
    sh.mark = (X, Y, Z); sh.caption = f"목표 ({X*1000:.0f}, {Y*1000:.0f}, {Z*1000:.0f}) mm - IK 푸는 중"; sh.frame(demo.FPS // 3)
    p = plan(X, Y, Z, log)
    if p is None:
        sh.caption = f"X {X*1000:.0f} Y {Y*1000:.0f} Z {Z*1000:.0f}: 해 없음 (레일 창 밖이거나 삽입 경로 없음)"; sh.frame(demo.FPS)
        return False
    s, path = p
    sh.caption = f"목표 ({X*1000:.0f}, {Y*1000:.0f}, {Z*1000:.0f}) mm → 레일 s = {s*1000:.0f} mm\n지금 자세 → pre-place -40 mm (관절 보간)"
    ok_t = sh.move(s, path[0], 2.0)
    log.append(f"  s = {s*1000:.0f} mm, 이동 관절 보간 충돌 없음: {ok_t}{sh.why}")
    sh.caption = f"삽입 +x 40 mm - 레일 고정, 5 mm 마다 IK 이어 풀기"
    ok_i = all(sh.move(s, qq, 0.12) for qq in path[1:])
    err = sh.tcp_err(X, Y, Z)
    log.append(f"  삽입 충돌 없음: {ok_i}{sh.why} | tcp 오차 {err[0]:.2f} mm, 축 {err[1]:.2f}° | q [deg] = {np.round(np.degrees(path[-1]), 1).tolist()}")
    sh.caption = f"도착 - tcp 오차 {err[0]:.2f} mm, 공구축 {err[1]:.2f}°, 충돌 {'없음' if ok_t and ok_i else '있음'}"
    sh.frame(demo.FPS)
    return True


RANGE = {"X": (560, 1195), "Y": (50, 510), "Z": (60, 600)}        # 슬라이더 범위 [mm] (레일 창·적재 구역 안)


def panel(sh, log):
    """뷰어 옆 tk 패널: 슬라이더를 끌면 빨간 점이 바로 따라가고, 이동 버튼이 IK → 이동."""
    import tkinter as tk
    root = tk.Tk(); root.title("xyz → 5제약 IK")
    vs = {k: tk.DoubleVar(value=v) for k, v in zip("XYZ", (990, 280, 190))}
    def on_slide(*_):
        sh.mark = tuple(vs[k].get() / 1000.0 for k in "XYZ")
    for k, (lo, hi) in RANGE.items():
        tk.Scale(root, label=f"{k} [mm]", variable=vs[k], from_=lo, to=hi, orient="horizontal", length=360, command=on_slide).pack(padx=8)
    status = tk.Label(root, text="슬라이더로 점을 잡고 이동", justify="left", anchor="w", wraplength=380); status.pack(fill="x", padx=8, pady=4)
    busy = [False]
    def go():
        if busy[0]:
            return
        busy[0] = True; n = len(log)
        try:
            goto(sh, *(vs[k].get() / 1000.0 for k in "XYZ"), log)
        finally:
            busy[0] = False
        status.config(text="\n".join(l.strip() for l in log[n:])); print("\n".join(log[n:]), flush=True)
    tk.Button(root, text="이동 (IK → 레일 s 역산 → 삽입)", command=go).pack(pady=(0, 8))
    on_slide(); sh.tick = root.update              # 이동 중에도 패널이 멈추지 않게 프레임마다 tk 이벤트 처리
    while sh.viewer.is_running() and root.winfo_exists():
        sh.frame()


def main():
    view = "--view" in sys.argv
    nums = [float(a) for a in sys.argv[1:] if a != "--view"]
    assert len(nums) % 3 == 0, "X Y Z 를 3개씩 [mm]"
    pts = [tuple(nums[i:i + 3]) for i in range(0, len(nums), 3)]
    sh = demo.Show(view, 1)                    # 상자 1개 모델이지만 숨긴 채 (들지 않음)
    sh.pose(0.0, demo.TRAVEL); sh.caption = "이동 자세에서 시작"; sh.frame(demo.FPS)
    log = []
    def run(p):
        n = len(log); goto(sh, *(np.array(p) / 1000.0), log); print("\n".join(log[n:]), flush=True)
    for p in pts:
        run(p)
    if view and not pts:
        try:
            panel(sh, log)
        except Exception as e:                 # 뷰어·패널 창을 닫으면 tk 가 예외를 낸다
            print(f"[패널 종료] {type(e).__name__}: {e}")
    sh.caption = "끝"; sh.frame(demo.FPS)
    sh.close()
    (HERE / "goto.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    if view:
        os._exit(0)                            # 뷰어 스레드 정리 중 인터프리터 종료가 코어 덤프 (glfw) → 바로 끝낸다


if __name__ == "__main__":
    main()
