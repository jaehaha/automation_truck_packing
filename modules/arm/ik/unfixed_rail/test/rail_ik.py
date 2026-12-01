"""레일 비고정 IK 실험 (rail_compensated_ik_experiment.md 방식) — x 제약을 뺀 5제약 IK → s = X − 210 − 접촉면 x(q) 로 레일 위치 역산.

    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/unfixed_rail/test/rail_ik.py [--starts 40] [--sample 30]

5제약 해는 목표 X 에 무관하므로 칸 (y, 높이) 마다 한 번만 푼다 (문서 §9 lookup).
  1. 5제약 (y, z, R) least squares 를 시작점 STARTS 개로 풀어 해 곡선 위의 점을 찾는다 (관절 한계는 bounds).
  2. 각 해에서 접촉면 x 를 25 mm 씩 옮기며 6제약으로 이어 풀어 (null-space 탐색) 곡선을 −300 ~ +700 격자에 채운다.
  3. 목표 X 마다 s = X − 210 − 접촉x ∈ [0, 1000] 인 격자점 중 벽 안 + σ_min 최대를 고른다. 창 안에 격자점이 없으면 창 경계에서 다시 푼다 (ok_edge).
  4. 고른 (s, q) 에서 레일 고정, 접촉면 −40 mm (pre-place) 를 이어 풀어 관절 점프를 본다 (실험 D 기구학 부분).
실험 A: 해석 Jacobian ↔ 유한차분, 무작위 (s, q) 왕복. 실험 C: 같은 scipy 로 5제약 1회 vs 6제약 × 레일 격자 시간.
벽 검사 = fixed_rail/common.inside_walls (x 무관 → 보상된 s 에서 다시 볼 장애물은 없음). 자기 충돌·든 상자·쌓인 상자는 보지 않는다.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "fixed_rail"))
import common as C  # noqa: E402

X_TARGETS = (560, 660, 785, 910, 1040, 1241)          # 접촉면 월드 X [mm]
OFFS = np.arange(-300, 701, 25)                         # 접촉면 x − 베이스 x 격자 (fixed_rail sweep 과 같음)
TOL_MM, TOL_DEG = 1.0, 0.5
L_CHAR = 0.25                                           # 회전행 가중 [m] (문서 §6 W)
R0 = C.TOOLS["x+"]                                      # roll 0, 공구축 = 베이스 +x
TOOL = C.TOOL_LEN / 1000.0
STATUS = ["ok", "ok_edge", "wall", "rail", "none"]


def contact_of(q):
    F = C.fk(q)[0, 5]
    return F[:3, 3] + F[:3, 2] * TOOL, F[:3, :3]


def res5(q, yz):
    """5제약 잔차: 접촉면 (y, z) + 회전 (x 자유)."""
    p, R = contact_of(q)
    return np.r_[p[1:] - yz, 0.2 * cv2.Rodrigues(R.T @ R0)[0].ravel()]


def res6(q, p_goal):
    p, R = contact_of(q)
    return np.r_[p - p_goal, 0.2 * cv2.Rodrigues(R.T @ R0)[0].ravel()]


def converged(q, p_goal):
    """(위치 mm, 회전 deg) 가 허용 안인지. p_goal 의 x 가 None 이면 x 는 보지 않는다."""
    p, R = contact_of(q)
    dp = p - np.where(np.isnan(p_goal), p, p_goal)
    return np.linalg.norm(dp) * 1000 < TOL_MM and np.degrees(np.linalg.norm(cv2.Rodrigues(R.T @ R0)[0])) < TOL_DEG


def jacobian(q):
    """베이스 기준 geometric Jacobian [6, 6] (행 v, w) — 접촉면 점. 관절축 = 프레임 i 의 z, 원점은 축 위."""
    links = C.fk(q)[0]
    pe = links[5, :3, 3] + links[5, :3, 2] * TOOL
    J = np.empty((6, 6))
    for i in range(6):
        z, p = links[i, :3, 2], links[i, :3, 3]
        J[:3, i], J[3:, i] = np.cross(z, pe - p), z
    return J


def sigma_min(q):
    J = jacobian(q) * np.r_[np.ones(3), np.full(3, L_CHAR)][:, None]
    return float(np.linalg.svd(J, compute_uv=False)[-1])


def pin_solve(q0, p_goal):
    """6제약: 접촉면 p_goal (m) 에 공구 +x, roll 0. 수렴하면 q, 아니면 None."""
    r = least_squares(res6, q0, args=(p_goal,), bounds=(C.JOINT_LO, C.JOINT_HI), xtol=1e-10, ftol=1e-10)
    return r.x if converged(r.x, p_goal) else None


def solve_cell(args):
    """한 칸 → dict(ok_ik[41], ok_wall[41], sigma[41], q[41,6], n_branch, t_reduced, t_full1)."""
    iy, ih, starts, seed = args
    yz = np.array([C.YS[iy], C.FLOOR_DOWN - C.HS[ih]]) / 1000.0
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    sols, raw_x, raw_wall, nfev, capped = [], [], [], [], 0
    for _ in range(starts):                                           # 1. 5제약 multi-start
        r = least_squares(res5, rng.uniform(C.JOINT_LO, C.JOINT_HI), args=(yz,),
                          bounds=(C.JOINT_LO, C.JOINT_HI), xtol=1e-10, ftol=1e-10)
        nfev.append(r.nfev); capped += r.status == 0
        if converged(r.x, np.r_[np.nan, yz]):
            raw_x.append(contact_of(r.x)[0][0] * 1000); raw_wall.append(bool(C.inside_walls(C.fk(r.x))[0]))
            if not any(np.abs(r.x - s).max() < np.radians(5) for s in sols):
                sols.append(r.x)
    t_reduced = time.perf_counter() - t0
    t0 = time.perf_counter()
    n = len(OFFS)
    ok_ik, ok_wall = np.zeros(n, bool), np.zeros(n, bool)
    sigma, qbest = np.full(n, -1.0), np.full((n, 6), np.nan)

    def record(k, q):
        w = bool(C.inside_walls(C.fk(q))[0])
        s = sigma_min(q)
        ok_ik[k] = True
        if w and (not ok_wall[k] or s > sigma[k]):                     # 벽 안 해는 벽 밖 해보다 항상 우선
            ok_wall[k], sigma[k], qbest[k] = True, s, q
        elif not ok_wall[k] and s > sigma[k] and np.isnan(qbest[k, 0]):
            sigma[k], qbest[k] = s, q                                  # 벽 밖 해라도 기록 (seed 용)

    for q in sols:                                                    # 2. 곡선 따라가기 (25 mm 격자)
        x0 = contact_of(q)[0][0] * 1000
        k0 = int(np.clip(np.round((x0 - OFFS[0]) / 25), 0, n - 1))
        for direction in (1, -1):
            qk, k = q, k0
            while 0 <= k < n:
                qs = pin_solve(qk, np.r_[OFFS[k] / 1000.0, yz])
                if qs is None:
                    break
                record(k, qs)
                qk, k = qs, k + direction
    t_trace = time.perf_counter() - t0
    t1 = time.perf_counter()                                          # 실험 C: 6제약 1회 (multi-start 같은 수) 시간
    for _ in range(starts):
        least_squares(res6, rng.uniform(C.JOINT_LO, C.JOINT_HI), args=(np.r_[0.525, yz],),
                      bounds=(C.JOINT_LO, C.JOINT_HI), xtol=1e-10, ftol=1e-10)
    pad = lambda v, fill: np.r_[v, np.full(starts - len(v), fill)]
    return dict(ok_ik=ok_ik, ok_wall=ok_wall, sigma=sigma, q=qbest, n_branch=len(sols), raw_x=pad(raw_x, np.nan),
                raw_wall=pad(np.array(raw_wall, bool), False), nfev=np.median(nfev), capped=capped,
                t_reduced=t_reduced, t_trace=t_trace, t_full1=time.perf_counter() - t1)


def experiment_a(rng, n=200):
    lines = []
    worst = 0.0
    for _ in range(50):                                               # Jacobian ↔ 유한차분
        q = rng.uniform(C.JOINT_LO, C.JOINT_HI)
        J, Jn = jacobian(q), np.empty((6, 6))
        for i in range(6):
            dq = np.zeros(6); dq[i] = 1e-5
            p1, R1 = contact_of(q + dq); p0, R_0 = contact_of(q - dq)
            Jn[:3, i] = (p1 - p0) / 2e-5
            S = R1 @ R_0.T                                                   # 미소 회전 → vee (cv2.Rodrigues 는 미소각을 0 으로 반올림)
            Jn[3:, i] = np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]]) / 2 / 2e-5
        worst = max(worst, np.abs(J - Jn).max())
    lines.append(f"A1 해석 Jacobian ↔ 유한차분 최대 차이 {worst:.2e} (m/rad, rad/rad)")
    lines.append("A2 s 만 바꾸면 접촉면은 [Δs, 0, 0] 이동, 회전 불변 — 월드 = (210 + s, ·, ·) + 베이스 FK 이므로 구성상 참")
    ok = 0
    for _ in range(n):                                                # A3 무작위 (s, q) 왕복: 자세 복원 평가
        q = rng.uniform(C.JOINT_LO, C.JOINT_HI)
        p, R = contact_of(q)
        s = rng.uniform(0, 1.0)
        X = 0.21 + s + p[0]
        best = None
        def r5(qq):
            pp, RR = contact_of(qq)
            return np.r_[pp[1:] - p[1:], 0.2 * cv2.Rodrigues(RR.T @ R)[0].ravel()]
        for _ in range(20):
            r = least_squares(r5, rng.uniform(C.JOINT_LO, C.JOINT_HI), bounds=(C.JOINT_LO, C.JOINT_HI), xtol=1e-10, ftol=1e-10)
            pp, RR = contact_of(r.x)
            s2 = X - 0.21 - pp[0]
            if (np.linalg.norm(pp[1:] - p[1:]) * 1000 < TOL_MM and np.degrees(np.linalg.norm(cv2.Rodrigues(RR.T @ R)[0])) < TOL_DEG
                    and 0 <= s2 <= 1.0):
                best = r.x
                break
        ok += best is not None
    lines.append(f"A3 무작위 (s, q) {n} 개 → 5제약 IK + s 역산으로 같은 월드 자세 (1 mm, 0.5°, s ∈ [0,1]) 복원 {ok}/{n}"
                 " (레일 창 때문에 해 곡선이 창 밖으로만 나가는 경우는 실패로 센다)")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=40)
    ap.add_argument("--select-only", action="store_true", help="칸별 계산 (약 16 분) 은 rail_ik.npz 에서 읽고 X 별 선택만 다시")
    a = ap.parse_args()
    ny, nh, n = len(C.YS), len(C.HS), len(OFFS)
    if a.select_only:
        G = np.load(HERE / "rail_ik.npz")
        ok_ik, ok_wall, sigma, qgrid, raw_x, raw_wall = G["ok_ik"], G["ok_wall"], G["sigma"], G["q_grid"], G["raw_x"], G["raw_wall"]
        log = G["log_compute"].tolist()
    else:
        log = [f"rail_ik.py — starts {a.starts}, 격자 {ny}×{nh}, 접촉x 격자 {OFFS[0]}..{OFFS[-1]} (25 mm), 허용 {TOL_MM} mm / {TOL_DEG}°, l={L_CHAR} m, seed 0"]
        log += experiment_a(np.random.default_rng(0))
        t0 = time.perf_counter()
        cells = [(iy, ih) for iy in range(ny) for ih in range(nh)]
        with Pool() as pool:
            res = pool.map(solve_cell, [(iy, ih, a.starts, iy * 1000 + ih) for iy, ih in cells])
        t_all = time.perf_counter() - t0
        ok_ik = np.array([r["ok_ik"] for r in res]).reshape(ny, nh, n)
        ok_wall = np.array([r["ok_wall"] for r in res]).reshape(ny, nh, n)
        sigma = np.array([r["sigma"] for r in res]).reshape(ny, nh, n)
        qgrid = np.array([r["q"] for r in res]).reshape(ny, nh, n, 6)
        raw_x = np.array([r["raw_x"] for r in res]).reshape(ny, nh, -1); raw_wall = np.array([r["raw_wall"] for r in res]).reshape(ny, nh, -1)
        t_red = np.array([r["t_reduced"] for r in res]); t_tr = np.array([r["t_trace"] for r in res]); t_f1 = np.array([r["t_full1"] for r in res])
        log.append(f"\n칸 {ny*nh} 개 계산 {t_all:.0f} s (32 코어, 사전계산). 칸당 1 코어: 5제약 multi-start {a.starts} 회 {np.median(t_red):.1f} s (p95 {np.percentile(t_red,95):.1f}),"
                   f" 곡선 따라가기 {np.median(t_tr):.1f} s; 비교용 6제약 multi-start {a.starts} 회 (offset 하나) {np.median(t_f1):.2f} s"
                   f" → 5제약 1 회 시작점은 6제약보다 약 {np.median(t_red)/np.median(t_f1):.0f} 배 느리다 (실험 C, 같은 scipy·CPU; cuRobo GPU 와는 비교 안 함)")
        log.append(f"5제약 least_squares: 시작점당 nfev 중앙값 {np.median([r['nfev'] for r in res]):.0f}, 반복 한도에 걸린 비율 {np.mean([r['capped'] for r in res])/a.starts*100:.1f}%")
        nb = np.array([r["n_branch"] for r in res])
        log.append(f"칸당 5제약 해 가지 수: 0 인 칸 {int((nb==0).sum())}, 중앙값 {np.median(nb):.0f}, 최대 {nb.max()}")
    log_compute = list(log)

    # 3. X 별 선택
    inset = (np.abs(C.YS) <= C.Y_HALF - 40)[:, None] & ((C.HS >= 40) & (C.HS <= C.ZONE_H - 40))[None, :]
    base = np.load(HERE.parents[1] / "fixed_rail" / "face_reach_x+.npz")
    b_off, b_ok = list(base["offsets"]), base["env"][:, :, :, 0] > 0
    nx = len(X_TARGETS)
    status = np.full((nx, ny, nh), 4, int)
    s_mm = np.full((nx, ny, nh), np.nan); q_sel = np.full((nx, ny, nh, 6), np.nan); sig_sel = np.full((nx, ny, nh), np.nan)
    pre_ok = np.zeros((nx, ny, nh), bool); pre_jump = np.full((nx, ny, nh), np.nan)
    rows = []
    log.append("\n실험 B/C — 벽 40 mm 안쪽 546 칸. 해 선택 = 창 안 벽 안 해 중 −50 mm 격자점도 되는 것 우선, σ_min 최대. 상태: ok(격자점) ok_edge(창 경계 재풀이) wall(창 안 해가 모두 벽 밖) rail(해 곡선이 창 밖) none(5제약 해 없음)")
    log.append(" X[mm] |  ok  ok_edge wall rail none | 커버 | fixed roll0 합집합(cuRobo) | unfixed만 / fixed만 | pre-place −40 mm 성공 | s 중앙값 | σ_min 중앙값 | 곡선 없이 §8 multi-start 만")
    for ix, X in enumerate(X_TARGETS):
        lo, hi = X - 1210, X - 210
        win = (OFFS >= lo) & (OFFS <= hi)
        bwin = np.array([(lo <= o <= hi) for o in b_off])
        b_union = b_ok[bwin].any(0)
        for iy in range(ny):
            for ih in range(nh):
                w, ik = ok_wall[iy, ih] & win, ok_ik[iy, ih] & win
                q = None
                if w.any():
                    ins = w & np.r_[False, False, ok_wall[iy, ih, :-2]]       # 접촉x −50 mm 격자점도 벽 안 해 (삽입 여유)
                    k = np.where(ins if ins.any() else w, sigma[iy, ih], -1).argmax(); q, off, st = qgrid[iy, ih, k], OFFS[k], 0
                elif ik.any():
                    st = 2
                elif ok_ik[iy, ih].any():
                    st = 3
                    yz = np.array([C.YS[iy], C.FLOOR_DOWN - C.HS[ih]]) / 1000.0
                    have = np.where(ok_ik[iy, ih])[0]
                    for edge in (hi, lo):                                # 창 경계에서 재풀이
                        if not (OFFS[0] <= edge <= OFFS[-1]):
                            continue
                        k = have[np.abs(OFFS[have] - edge).argmin()]
                        qs = pin_solve(qgrid[iy, ih, k], np.r_[edge / 1000.0, yz])
                        if qs is not None and C.inside_walls(C.fk(qs))[0]:
                            q, off, st = qs, edge, 1
                            break
                        if qs is not None:
                            st = 2
                else:
                    st = 4
                status[ix, iy, ih] = st
                if q is not None:
                    s = X - 210 - off
                    s_mm[ix, iy, ih], q_sel[ix, iy, ih], sig_sel[ix, iy, ih] = s, q, sigma_min(q)
                    yz = np.array([C.YS[iy], C.FLOOR_DOWN - C.HS[ih]]) / 1000.0
                    qp = pin_solve(q, np.r_[(off - 40) / 1000.0, yz])  # 4. pre-place, 레일 고정
                    if qp is not None and C.inside_walls(C.fk(qp))[0]:
                        pre_ok[ix, iy, ih] = True
                        pre_jump[ix, iy, ih] = np.degrees(np.abs(qp - q).max())
                rows.append([X, int(C.YS[iy]), int(C.HS[ih]), STATUS[st], "" if q is None else f"{s:.0f}",
                             "" if q is None else f"{sig_sel[ix,iy,ih]:.4f}", int(pre_ok[ix, iy, ih]),
                             "" if np.isnan(pre_jump[ix, iy, ih]) else f"{pre_jump[ix,iy,ih]:.1f}"]
                            + ([] if q is None else [f"{v:.1f}" for v in np.degrees(q)]))
        plain = ((raw_x >= lo) & (raw_x <= hi) & raw_wall).any(-1)[inset]      # 문서 §8 multi-start 만 (곡선 따라가기 없이)
        st_in = status[ix][inset]
        cnt = [(st_in == k).sum() for k in range(5)]
        cov = (st_in <= 1)
        only_u, only_f = (cov & ~b_union[inset]).sum(), (~cov & b_union[inset]).sum()
        log.append(f" {X:5d} | {cnt[0]:4d} {cnt[1]:5d} {cnt[2]:5d} {cnt[3]:4d} {cnt[4]:4d} | {100*cov.mean():5.1f}% | {100*b_union[inset].mean():5.1f}%"
                   f" | {only_u:3d} / {only_f:3d} | {pre_ok[ix][inset].sum():3d}/{cov.sum():3d}"
                   f" | {np.nanmedian(s_mm[ix][inset]):5.0f} | {np.nanmedian(sig_sel[ix][inset]):.4f} | §8 만 {100*plain.mean():5.1f}%")
        if only_f:
            diff = [(int(C.YS[iy]), int(C.HS[ih])) for iy, ih in np.argwhere(~(status[ix] <= 1) & b_union & inset)]
            log.append(f"        fixed(cuRobo) 만 되는 칸 (샘플링 미스로 본다, 물리적 불가 아님): {diff[:12]}{' …' if len(diff) > 12 else ''}")
    log.append("\n칸별 해 곡선 폭 (벽 안 격자점 수, 창 무관): 0 인 칸 "
               f"{int((ok_wall.sum(-1)[inset] == 0).sum())}, 중앙값 {np.median(ok_wall.sum(-1)[inset]):.0f} × 25 mm")
    jumps = pre_jump[np.isfinite(pre_jump)]
    log.append(f"pre-place −40 mm 관절 점프 (성공 칸): 중앙값 {np.median(jumps):.1f}°, 최대 {jumps.max():.1f}°")

    text = "\n".join(log)
    print(text)
    (HERE / "rail_ik.log").write_text(text + "\n", encoding="utf-8")
    np.savez(HERE / "rail_ik.npz", log_compute=np.array(log_compute), raw_x=raw_x, raw_wall=raw_wall, offs=OFFS, ys=C.YS, hs=C.HS, x_targets=np.array(X_TARGETS), ok_ik=ok_ik, ok_wall=ok_wall,
             sigma=sigma, q_grid=qgrid, status=status, s_mm=s_mm, q_sel=q_sel, sigma_sel=sig_sel, pre_ok=pre_ok, pre_jump=pre_jump,
             base_union=np.array([b_ok[np.array([(X-1210 <= o <= X-210) for o in b_off])].any(0) for X in X_TARGETS]))
    import csv
    with (HERE / "rail_ik.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["X_mm", "y_mm", "h_mm", "status", "s_mm", "sigma_min", "preplace_ok", "preplace_jump_deg", "J1", "J2", "J3", "J4", "J5", "J6"])
        w.writerows(rows)
    (HERE / "settings.json").write_text(json.dumps(dict(starts=a.starts, seed="iy*1000+ih", tol_mm=TOL_MM, tol_deg=TOL_DEG, l_char_m=L_CHAR,
                                                        offs_mm=[int(o) for o in OFFS], x_targets_mm=list(X_TARGETS), solver="scipy least_squares trf, bounds=joint limits"),
                                                   indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
