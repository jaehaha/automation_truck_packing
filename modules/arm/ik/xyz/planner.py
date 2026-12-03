"""좌표 (X, Y, Z) → 5제약 IK → 레일 위치 역산 → 삽입 경로. MuJoCo 없이 쓴다 (GUI sim/실물 작업, goto.py, sim/demo.py 공용).

    plan(X, Y, Z, calib, log) → (s_mm, rows_deg) 또는 None
      rows_deg: pre-place(접촉면 −pre_mm) 부터 목표까지 step_mm 간격의 관절 행 [J1..J6] deg
    calib: load_calib() (실물, calib.json) 또는 SIM_CALIB (MuJoCo 모델값)
    calibrate((X, Y, Z), (X', Y', Z')) → 명령 좌표로 간 뒤 실측한 컨테이너 좌표로 calib.json 베이스 위치 보정

lookup(unfixed_rail/test/rail_ik.npz) 은 베이스 좌표·공구 160 mm 기준이라 (Y, Z) → 베이스 (y, z) 변환과 s 계산에만 보정값이 들어간다.
벽 검사는 _inside: 옆벽·바닥은 월드 고정 (컨테이너 실측 좌표 = 모델 월드), 천장(장착면) 은 베이스 기준 — 보정으로 베이스가 옮겨도 맞다.
lookup 의 ok_wall 은 베이스가 가운데(280, 672) 라고 보고 미리 계산한 값이라 후보 거르기에 쓰지 않는다 (ok_ik + _inside 재검사).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "fixed_rail"), str(HERE.parent / "unfixed_rail" / "test")]
import common as C                      # noqa: E402  FK, 치수, 벽 검사 (베이스 좌표)
import rail_ik as RK                    # noqa: E402  5제약 IK (res5, pin_solve, sigma_min, contact_of)

CALIB_PATH = HERE / "calib.json"
LOOK = dict(np.load(HERE.parent / "unfixed_rail" / "test" / "rail_ik.npz"))   # 바로 다 읽는다 (fork 뒤 지연 로딩 공유 → BadZipFile)
SIM_CALIB = dict(base_x0_mm=210, base_y_mm=280, base_z_mm=672, tcp_mm=147.5, rail_mm=[0, 1000], pre_mm=40, step_mm=5)  # manibox 모델값


def load_calib(path=CALIB_PATH) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in SIM_CALIB if k not in d]
    if missing:
        raise ValueError(f"{path}: 빠진 값 {missing}")
    return d


WALL_Y = (280 - C.Y_HALF, 280 + C.Y_HALF)      # 옆벽 월드 y [mm] (40, 520)
FLOOR_Z = 672 - C.FLOOR_DOWN                    # 바닥판 월드 z [mm] (52)


def _inside(q, calib) -> bool:
    """common.inside_walls 와 같은 검사 (팔꿈치·손목·플랜지를 반지름 R_ARM 구로) 를 calib 의 베이스 위치로.
    base_y 280, base_z 672 (SIM_CALIB) 이면 inside_walls 와 같다."""
    p = C.fk(q)[0][[2, 3, 5], :3, 3] * 1000
    r = C.R_ARM - C.WALL_SLACK
    Yw, Zw = calib["base_y_mm"] - p[:, 1], calib["base_z_mm"] - p[:, 2]
    return bool(((Yw >= WALL_Y[0] + r) & (Yw <= WALL_Y[1] - r) & (Zw >= FLOOR_Z + r) & (p[:, 2] >= r)).all())


def calibrate(commanded, measured, path=CALIB_PATH) -> dict:
    """좌표계 보정: (X, Y, Z) 를 명령해 간 뒤 실측한 컨테이너 좌표 (X', Y', Z') 로 calib.json 의 베이스 위치를 고친다.
    월드 = 베이스 + 팔 (평행이동만) 이라 실측 − 명령 차이를 base_x0/base_y/base_z 에 그대로 더하면 된다.
    같은 (s, q) 를 새 calib 로 다시 풀면 X' 가 나온다. → {"old", "new", "delta_mm"}. 회전·레일 스케일 오차는 잡지 않는다."""
    d = load_calib(path)
    delta = (np.asarray(measured, float) - np.asarray(commanded, float)).tolist()
    old = {k: d[k] for k in ("base_x0_mm", "base_y_mm", "base_z_mm")}
    for k, dv in zip(old, delta):
        d[k] = round(old[k] + dv, 2)
    d.setdefault("history", []).append(dict(commanded=list(map(float, commanded)), measured=list(map(float, measured)), delta_mm=[round(v, 2) for v in delta]))
    Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return dict(old=old, new={k: d[k] for k in old}, delta_mm=delta)


def candidates(X, Y, Z, calib, log):
    """→ [(s_mm, q_rad, contact_x_mm), …] 좋은 순. lookup 칸의 해를 seed 로 정확한 (y, z, R) 을 다시 푼다."""
    yb, zb = (calib["base_y_mm"] - Y) / 1000.0, (calib["base_z_mm"] - Z) / 1000.0            # 베이스 좌표 [m]
    iy = int(np.abs(LOOK["ys"] - yb * 1000).argmin()); ih = int(np.abs(C.FLOOR_DOWN - zb * 1000 - LOOK["hs"]).argmin())
    offs, ok_wall, sig, qg = LOOK["offs"], LOOK["ok_ik"][iy, ih], LOOK["sigma"][iy, ih], LOOK["q_grid"][iy, ih]   # ok_ik: 벽은 _inside 로 다시 본다
    lo, hi = calib["rail_mm"]
    s_of = lambda off: X - calib["base_x0_mm"] - (off - C.TOOL_LEN + calib["tcp_mm"])      # 접촉x 는 공구 160 기준 → 실제 tcp 로 환산
    win = np.array([lo <= s_of(o) <= hi for o in offs])
    cand = ok_wall & win
    margin = cand & np.r_[False, False, ok_wall[:-2]]                                       # −50 mm 격자점도 벽 안 = 삽입 여유
    order = np.argsort(-np.where(margin, sig + 1, np.where(cand, sig, -1)))
    out = []
    for k in order:
        if not cand[k]:
            break
        r = least_squares(RK.res5, qg[k], args=(np.array([yb, zb]),), bounds=(C.JOINT_LO, C.JOINT_HI), xtol=1e-10, ftol=1e-10)
        q = r.x
        if not RK.converged(q, np.r_[np.nan, yb, zb]) or not _inside(q, calib):
            continue
        cx = RK.contact_of(q)[0][0] * 1000
        s = s_of(cx)
        if lo <= s <= hi:
            out.append((s, q, cx))
    log.append(f"  lookup 칸 (y {LOOK['ys'][iy]:+d}, h {LOOK['hs'][ih]}) → 후보 {len(out)} 개 (레일 창 안·벽 안·재풀이 성공)"
               + (f", 1순위 접촉x {out[0][2]:+.1f} mm, s = {out[0][0]:.0f} mm, σ_min {RK.sigma_min(out[0][1]):.4f}" if out else " → 해 없음"))
    return out


def plan(X, Y, Z, calib, log):
    """→ (s_mm, rows_deg [pre-place … 목표]) 또는 None. 삽입 경로(레일 고정, 접촉면 −pre → 0) 가 이어 풀리는 첫 후보."""
    yb, zb = (calib["base_y_mm"] - Y) / 1000.0, (calib["base_z_mm"] - Z) / 1000.0
    pre, step = calib["pre_mm"] / 1000.0, calib["step_mm"] / 1000.0
    n_need = int(round(pre / step)) + 1
    for s, q, off in candidates(X, Y, Z, calib, log):
        path, qk = [], q
        for dx in np.arange(-pre, 1e-9, step)[::-1]:
            qk = RK.pin_solve(qk, np.array([off / 1000.0 + dx, yb, zb]))
            if qk is None or not _inside(qk, calib):
                break
            path.append(qk)
        if len(path) == n_need:
            rows = np.degrees(path[::-1])
            jumps = np.abs(np.diff(rows, axis=0)).max(1)
            log.append(f"  채택 접촉x {off:+.1f} mm, s = {s:.0f} mm, 삽입 {len(rows)} 행, 관절 점프 최대 {jumps.max():.1f}°")
            return float(s), rows
        log.append(f"  접촉x {off:+.1f}: 삽입 경로 이어 풀기 실패 ({len(path)} 점) → 다음 후보")
    return None


def plan_down(X, Y, Z, calib, log):
    """흡착컵이 연직 아래를 보는 자세로 (X, Y, Z) 에 — 좌표계 보정용 (컵 끝 아래 바닥에서 X, Y 를 바로 잴 수 있다).
    → (s_mm, rows_deg [목표 위 … 목표], step_mm 간격으로 수직 하강) 또는 None. plan() 과 같은 형식이라 실행 코드는 같다.
    레일은 목표에서 ±100 mm 비켜 선 곳부터 레일 창 안에서 처음 풀리는 곳. 컵 축 둘레 회전(roll) 은 자유."""
    yb, zb = (calib["base_y_mm"] - Y) / 1000.0, (calib["base_z_mm"] - Z) / 1000.0
    tcp, pre, step = calib["tcp_mm"] / 1000.0, calib["pre_mm"] / 1000.0, calib["step_mm"] / 1000.0
    lo, hi = calib["rail_mm"]
    lim_lo, lim_hi = np.asarray(C.JOINT_LO, float), np.asarray(C.JOINT_HI, float)

    def solve(flange_xyz, seed):
        def res(q):
            F = C.fk(q)[0, 5]
            return np.r_[(F[:3, 3] - flange_xyz) * 1000.0, (F[:3, 2] - [0.0, 0.0, 1.0]) * 100.0]   # 위치 mm, 컵 축 = 베이스 +z (아래)
        r = least_squares(res, np.clip(seed, lim_lo, lim_hi), bounds=(lim_lo, lim_hi), xtol=1e-10, ftol=1e-10)
        return r.x if np.abs(res(r.x)).max() < 0.05 and _inside(r.x, calib) else None

    # 컵이 아래를 보는 자세는 낮은 곳에서만 닿는다 (손목 한계) → 목표 위 pre_mm 가 안 풀리면 10 mm 씩 낮춰서 시작한다
    rng = np.random.default_rng(0)
    for start_h in np.arange(pre, step - 1e-9, -0.010):
        heights = np.r_[np.arange(start_h, 1e-9, -step), 0.0]              # 목표 위 start_h → 0
        for off in (100, -100, 150, -150, 50, -50, 0, 200, -200, 250, -250, 300, -300):   # 팔 바로 아래(0)는 팔꿈치가 옆벽 밖으로 나간다
            s = X - calib["base_x0_mm"] - off
            if not lo <= s <= hi:
                continue
            flange = lambda h: np.array([off / 1000.0, yb, zb - tcp - h])
            starts = [q for q in (solve(flange(heights[0]), rng.uniform(lim_lo, lim_hi)) for _ in range(12)) if q is not None]
            for q in sorted(starts, key=lambda q: -np.minimum(q - lim_lo, lim_hi - q).min()):   # 관절 한계에서 먼 해부터
                path = [q]
                for h in heights[1:]:
                    nxt = solve(flange(h), path[-1])
                    if nxt is None or np.abs(np.degrees(nxt - path[-1])).max() > 10.0:
                        break
                    path.append(nxt)
                if len(path) == len(heights):
                    rows = np.degrees(path)
                    log.append(f"  컵 아래로: 접촉x {off:+d} mm, s = {s:.0f} mm, 목표 위 {start_h * 1000:.0f} mm 에서 수직 하강 {len(rows)} 행, "
                               f"관절 한계 여유 {np.degrees(np.minimum(path[-1] - lim_lo, lim_hi - path[-1]).min()):.1f}°")
                    return float(s), rows
        log.append(f"  컵 아래로: 목표 위 {start_h * 1000:.0f} mm 에서 시작하는 해 없음 → 더 낮게")
    return None


def check_path(free, waypoints, held=-1):
    """관절 보간 경로의 충돌 검사. free(q7) 는 Stacker.free. → 처음 걸린 구간 번호 또는 None."""
    for i, (a, b) in enumerate(zip(waypoints[:-1], waypoints[1:])):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(max(2, np.ceil(abs(b[0] - a[0]) / 0.01), np.ceil(np.abs(b[1:] - a[1:]).max() / 0.03))) + 1
        if not all(free(a + (b - a) * t, held) for t in np.linspace(0, 1, n)[1:]):
            return i
    return None


if __name__ == "__main__":
    a = [float(v) for v in sys.argv[1:4]]
    calib = SIM_CALIB if "--sim" in sys.argv else load_calib()
    log = []
    p = plan(*a, calib, log)
    print("\n".join(log))
    if p:
        print(f"s = {p[0]:.1f} mm\npre-place q = {np.round(p[1][0], 1).tolist()}\n목표 q = {np.round(p[1][-1], 1).tolist()}")
