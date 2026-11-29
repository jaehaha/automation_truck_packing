"""Offline-only test-path planner; reads a saved feedback snapshot, never CAN.

Builds a reviewed candidate to CF (300, 300, 0) mm with a 20 mm precontact
stop. The collision scene is a reference model, not a calibrated real scene.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from itertools import product
from time import perf_counter
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules/transform"))
from manibox_fk import forward_kinematics, load_config  # noqa: E402

JOINT_LO = np.radians([-150, 0, -170, -100, -70, -170])
JOINT_HI = np.radians([150, 180, 0, 100, 70, 170])


def reference_scene():
    root = ET.parse(ROOT / "modules/arm/model/manibox_modified.xml").getroot()
    root.find("compiler").set("meshdir", str(ROOT / "modules/arm/assets"))
    # The reference robot mounting plane is MW z=.672; CF z=.620 maps the
    # measured floor to MW z=.052. This is a model alignment, not a measurement
    # of the real floor-to-frame-bottom distance.
    floor = root.find("worldbody/geom[@name='floor']")
    floor.set("pos", "0 0 .052")
    floor.set("contype", "1")
    floor.set("conaffinity", "4")
    link6 = root.find(".//body[@name='link6']")
    for g in list(link6.findall("geom")):
        if g.get("mesh") in ("gripper_body", "suction_tool") or g.get("name") == "suction_cup":
            link6.remove(g)
    for attrs in (
        {"name": "test_tool_stem", "pos": "0 0 .0675", "size": ".009 .0675"},
        {"name": "test_tool_cup", "pos": "0 0 .1475", "size": ".014 .0125"},
    ):
        ET.SubElement(link6, "geom", {"class": "arm", "type": "cylinder", **attrs})
    root.find(".//site[@name='tcp']").set("pos", "0 0 .160")
    root.find(".//joint[@name='joint6']").set("range", f"{JOINT_LO[5]} {JOINT_HI[5]}")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, mujoco.MjData(model)


class Planner:
    def __init__(self, snapshot):
        self.c = load_config()
        if not (np.allclose(self.c["mount"]["base_at_rail_zero_m"], [.21, .28, .62])
                and np.allclose(self.c["mount"]["rpy_rad"], [np.pi, 0, 0])
                and np.allclose(self.c["tool"]["translation_m"], [0, 0, .16])
                and np.allclose(self.c["tool"]["rpy_rad"], [0, 0, 0])):
            raise ValueError("Reference collision scene needs rebuilding for the changed installation config")
        if snapshot.get("initial_rail_mm") != 0:
            raise ValueError("This reviewed candidate starts at user-confirmed rail 0 mm")
        self.snapshot = snapshot
        self.start = np.r_[0.0, np.radians(snapshot["joint_deg"])]
        self.m, self.d = reference_scene()
        self.checks = 0

    def fk(self, state):
        return forward_kinematics(state[1:], state[0], self.c)["tcp"]

    def valid(self, state, floor_clearance=.008):
        self.checks += 1
        if not 0 <= state[0] <= 1 or np.any(state[1:] < JOINT_LO) or np.any(state[1:] > JOINT_HI):
            return False
        t = self.fk(state)
        p = t[:3, 3]
        rim_z = p[2] - .014 * np.sqrt(max(0, 1 - t[2, 2] ** 2))
        if rim_z < floor_clearance - 1e-7:
            return False
        if not (-.02 <= p[0] <= 1.58 and .02 <= p[1] <= .54):
            return False
        self.d.qpos[:] = state
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        return not any(contact.dist < -.0004 for contact in self.d.contact)

    def edge(self, a, b, floor_clearance):
        diff = np.abs(b - a)
        count = int(max(2, np.ceil(diff[0] / .004), np.ceil(diff[1:].max() / np.radians(.5)))) + 1
        return all(self.valid(a + (b - a) * t, floor_clearance) for t in np.linspace(0, 1, count))

    def down_pose(self, target, rail, near=None):
        def residual(q):
            t = self.fk(np.r_[rail, q])
            return np.r_[(t[:3, 3] - target) * 20, (t[:3, 2] - [0, 0, -1]) * 2]

        # Along an already vertical, planar descent only shoulder, elbow and
        # wrist pitch need to change. Remove the redundant wrist-roll variable.
        if near is not None:
            previous = self.fk(np.r_[rail, near])
            if (np.linalg.norm(previous[:2, 3] - target[:2]) < 1e-7
                    and np.linalg.norm(previous[:3, 2] - [0, 0, -1]) < 1e-7
                    and abs(near[3]) < 1e-7):
                pitch = [1, 2, 4]

                def with_pitch(values):
                    q = near.copy()
                    q[pitch] = values
                    return q

                fit = least_squares(lambda values: residual(with_pitch(values)), near[pitch],
                                    bounds=(JOINT_LO[pitch], JOINT_HI[pitch]),
                                    ftol=1e-11, xtol=1e-11, gtol=1e-11)
                q = with_pitch(fit.x)
                if np.linalg.norm(residual(q)) < 1e-7:
                    return np.r_[rail, q]
        seeds = ([near] if near is not None else []) + [
            np.radians([0, 100, -100, 0, 0, 129]),
            np.radians([35, 20, -35, 0, -65, 129]),
            np.radians([145, 20, -40, 0, -50, 129]),
        ]
        for seed in seeds:
            fit = least_squares(residual, np.clip(seed, JOINT_LO + 1e-9, JOINT_HI - 1e-9),
                                bounds=(JOINT_LO, JOINT_HI), max_nfev=350,
                                ftol=1e-11, xtol=1e-11, gtol=1e-11)
            if np.linalg.norm(residual(fit.x)) < 1e-7:
                fit.x[-1] = self.start[-1]  # Coaxial TCP: preserve wrist roll.
                return np.r_[rail, fit.x]
        raise RuntimeError(f"No accurate downward-cup IK at {target.tolist()}, rail={rail}")

    def plan(self, target_mm=(300, 300, 0), rail_mm=120):
        began = perf_counter()
        target = np.asarray(target_mm, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all() or target[2] != 0:
            raise ValueError("Expected finite X, Y and floor height Z=0 in millimeters")
        if not 0 < rail_mm <= 1000:
            raise ValueError("Final rail position must be in (0, 1000] mm")
        if not self.valid(self.start):
            raise RuntimeError("Snapshot start fails reference-scene checks")
        rail = rail_mm / 1000
        hover_mm = target + [0, 0, 20]
        hover = self.down_pose(hover_mm / 1000, rail, self.start[1:])
        candidates = []
        start_deg = np.degrees(self.start[1:])
        if rail_mm == 120 and tuple(target) == (300, 300, 0):
            j1_seeds, j4_seeds = (17,), (0,)
        else:
            j1_seeds = (17, 25, 34, round(start_deg[0]))
            j4_seeds = (0, 20, 40, round(start_deg[3]))
        for j1, j2, j3, j4, j5 in product(j1_seeds, (30, 50, 70, 90, 110, 130),
                                           (-35, -40, -60, -80, -100, -120, -140, -160),
                                           j4_seeds, (60, 40, 20, 0, -20, -40, -55, -60)):
            x = np.r_[0, np.radians([j1, j2, j3, j4, j5, start_deg[5]])]
            cost = np.linalg.norm(x[1:] - self.start[1:]) + np.linalg.norm(x[1:] - hover[1:])
            candidates.append((cost, x))
        via = next((x for _, x in sorted(candidates, key=lambda pair: pair[0])
                    if self.valid(x, .05) and self.edge(self.start, x, .05) and self.edge(x, hover, .015)), None)
        if via is None:
            raise RuntimeError("No checked intermediate route found")
        descent = [hover]
        for z in np.linspace(.02, 0, 21)[1:]:
            descent.append(self.down_pose(np.r_[target[:2] / 1000, z], rail, descent[-1][1:]))

        points = []
        segments = []
        clock = 0.0
        max_joint_speed = np.radians(2.0)
        max_rail_speed = .005
        max_tcp_speed = .005

        def append_segment(nodes, name, contact=False, clearance=.015):
            nonlocal clock
            begin = clock
            for a, b in zip(nodes[:-1], nodes[1:]):
                diff = np.abs(b - a)
                n = int(max(16, np.ceil(diff[0] / .002), np.ceil(diff[1:].max() / np.radians(.25)))) + 1
                us = np.linspace(0, 1, n)
                # Smooth endpoint velocities. The time profile is a proposed
                # command profile only; it does not describe measured motion.
                easing = 10 * us**3 - 15 * us**4 + 6 * us**5
                states = [a + (b - a) * h for h in easing]
                poses = [self.fk(x) for x in states]
                dp_du = np.gradient(np.array([t[:3, 3] for t in poses]), us, axis=0)
                duration = max(1.875 * diff[0] / max_rail_speed,
                               1.875 * diff[1:].max() / max_joint_speed,
                               np.linalg.norm(dp_du, axis=1).max() / (.001 if contact else max_tcp_speed), .15)
                for u, state, pose in zip(us, states, poses):
                    if points and u == 0:
                        continue
                    if not self.valid(state, 0 if contact else clearance):
                        raise RuntimeError(f"Interpolated path fails reference checks: {name}, u={u}")
                    points.append({"t": round(clock + float(u) * duration, 6),
                                   "rail_mm": round(float(state[0]) * 1000, 6),
                                   "q_deg": np.degrees(state[1:]).round(7).tolist(),
                                   "tcp_mm": (pose[:3, 3] * 1000).round(6).tolist(),
                                   "stage": name})
                clock += duration
            segments.append({"name": name, "start_s": round(begin, 6), "end_s": round(clock, 6)})

        append_segment([self.start, via], "중간 자세로 이동 · 레일 0 유지", clearance=.05)
        append_segment([via, hover], f"레일 {rail_mm:g} mm 이동 · 목표 위 20 mm 접근")
        append_segment(descent, "컵을 아래로 유지 · 20 mm 수직 하강 (가상 접촉)", contact=True)
        stamp = self.snapshot.get("frames", {}).get("0x2a5", {}).get("timestamp")
        return {
            "title": f"({', '.join(f'{value / 10:g}' for value in target)}) cm 수직 접근",
            "target_mm": target.tolist(), "precontact_mm": hover_mm.tolist(),
            "target_axis_cf": [0, 0, -1],
            "initial_rail_mm": 0, "final_rail_mm": rail_mm,
            "initial_joint_deg": self.snapshot["joint_deg"],
            "config_used": self.c,
            "snapshot_time": datetime.fromtimestamp(stamp, ZoneInfo("Asia/Seoul")).isoformat() if stamp else None,
            "duration_s": round(clock, 6), "points": points, "segments": segments,
            "planning_s": round(perf_counter() - began, 4),
            "speed_caps": {"joint_deg_s": 2, "rail_mm_s": 5, "tcp_mm_s": 5, "last_descent_tcp_mm_s": 1},
            "validation": {"reference_collision_checks": self.checks,
                           "reference_model": "manibox_modified.xml; aligned floor and mounting height; simplified 160 mm tool",
                           "required_stage1_cup_rim_clearance_mm": 50,
                           "required_stage2_cup_rim_clearance_mm": 15,
                           "physical_collision_validation": False,
                           "hardware_commands_sent": 0},
            "notes": ["시작 관절은 저장한 실물 피드백, 레일 0은 사용자 확인",
                      f"바닥을 피하기 위해 중간 자세를 사용하고 레일을 {rail_mm:g} mm 이동하는 후보 경로",
                      "20 mm 접근점 이후의 바닥 접촉은 미리보기 단계이며 실물 동작은 수행하지 않음",
                      "관절 한계·환경·공구 형상은 참고 모델. 실제 장애물 및 설치 보정은 검증 전"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--target-mm", type=float, nargs=3, default=(300, 300, 0))
    parser.add_argument("--final-rail-mm", type=float, default=120)
    parser.add_argument("--duration", type=float, help="Optional nominal playback duration")
    parser.add_argument("--output", type=Path, default=ROOT / "pipeline/settings/manibox_test_path.json")
    args = parser.parse_args()
    result = Planner(json.loads(args.snapshot.read_text())).plan(args.target_mm, args.final_rail_mm)
    if args.duration is not None:
        from cartesian_test_motion import retime_plan

        result = retime_plan(result, args.duration)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({key: result[key] for key in ("target_mm", "final_rail_mm", "planning_s", "duration_s", "segments", "validation")}, ensure_ascii=False, indent=2))
