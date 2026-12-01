"""실제 코드 (skills.solve_ik) 를 align_real 과 같은 인자로 직접 불러 본다 (cuRobo, GPU):

    ~/miniconda3/envs/capstone2/bin/python test/align/solve_ik_direct.py

align_real 의 접촉 단계: q_ref = 관측 자세 + (가르친 접촉 - 가르친 관측), solve_ik(호버, q_ref), solve_ik(접촉, q_ref).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "arm"))
import skills   # noqa: E402

saved = json.loads(skills.TARGET_MARKER.read_text(encoding="utf-8"))
q_view, q_contact = np.array(saved["q_deg"], float), np.array(saved["contact_q_deg"], float)
G_view = skills.flange_pose(q_view)
hover, contact = skills.contact_flange_goals(G_view, G_view, skills.flange_pose(q_contact))
q_ref = q_view + q_contact - q_view


def call(name, T, ref):
    try:
        q = skills.solve_ik(T, ref)
        F = skills.flange_pose(q)
        print(f"  {name}: 해 {np.round(q, 1)} · piper_sdk FK 와 목표의 위치 차이 {np.linalg.norm(F[:3, 3] - T[:3, 3]) * 1000:.1f} mm")
    except skills.MotionFault as fault:
        print(f"  {name}: MotionFault — {fault}")


for d in (0, 200, -200):
    print(f"d = {d:+d} mm")
    for name, T, ref in (("관측", G_view, q_view), ("호버", hover, q_ref), ("접촉", contact, q_ref)):
        T = T.copy()
        T[0, 3] += d / 1000
        call(name, T, ref)
