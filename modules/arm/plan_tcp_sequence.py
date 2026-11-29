"""Model-checked TCP legs for the ManiBox arm and rail."""
from __future__ import annotations

from itertools import product
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from cartesian_test_motion import rail_profile_for_limits, rail_time
from plan_cartesian_test import JOINT_HI, JOINT_LO, Planner

AXES = {"vertical": np.array([0., 0., -1.]), "horizontal": np.array([1., 0., 0.])}
TRAVEL_CLEARANCE = .015
ARM_CAP = 18.0  # deg/s, below the tracking watchdog's 20 deg/s
RAIL_CAP = 300.0  # mm/s
RAIL_ACCEL = 200.0  # mm/s²
TCP_CAP = 85.0  # mm/s
CONTACT_CAP = 5.0  # mm/s


class PlanningError(ValueError):
    pass


class SequencePlanner:
    def __init__(self):
        self.model = Planner({"initial_rail_mm": 0, "joint_deg": [0] * 6})

    def _ik(self, target, axis, seed, *, fixed_rail):
        roll = seed[-1]
        lo, hi = np.r_[0, JOINT_LO[:5]], np.r_[1, JOINT_HI[:5]]
        active = slice(1, 6) if fixed_rail else slice(0, 6)

        def state(values):
            return np.r_[seed[0], values, roll] if fixed_rail else np.r_[values, roll]

        reference = seed[active]

        def residual(values):
            pose = self.model.fk(state(values))
            return np.r_[15 * (pose[:3, 3] - target), pose[:3, 2] - axis,
                         .001 * (values - reference)]

        fit = least_squares(residual, np.clip(reference, lo[active] + 1e-10, hi[active] - 1e-10),
                            bounds=(lo[active], hi[active]), max_nfev=80,
                            ftol=1e-9, xtol=1e-9, gtol=1e-9)
        result = state(fit.x)
        pose = self.model.fk(result)
        if (np.linalg.norm(pose[:3, 3] - target) <= .000025
                and np.linalg.norm(pose[:3, 2] - axis) <= .0003):
            return result
        return None

    def _goal_candidates(self, target, axis, start):
        x = target[0]
        base_x = self.model.c["mount"]["base_at_rail_zero_m"][0]
        # Try the existing rail position, then vary the rail and arm together.
        postures = (
            (start[:6], True),
            (start[:6], False),
            (np.r_[np.clip(x - base_x + .03, 0, 1), np.radians([34, 18, -37, 0, -65])], False),
            (np.r_[np.clip(x - base_x + .03, 0, 1), np.radians([34, 18, -37, 0, -65])], True),
            (np.r_[np.clip(x - base_x - .20, 0, 1), np.radians([0, 35, -90, 0, 20])], False),
            (np.r_[np.clip(x - base_x + .48, 0, 1), np.radians([0, 10, -135, 0, 45])], False),
            (np.r_[start[0], np.radians([0, 60, -90, 0, 30])], True),
            (np.r_[np.clip(x - base_x - .15, 0, 1), np.radians([145, 25, -45, 0, -55])], False),
            (np.r_[np.clip(x - base_x, 0, 1), np.radians([-70, 90, -110, 30, 30])], False),
        )
        seen = []
        for posture, fixed in postures:
            result = self._ik(target, axis, np.r_[posture, start[-1]], fixed_rail=fixed)
            if result is not None and not any(np.linalg.norm(result - old) < .015 for old in seen):
                seen.append(result)
                yield result

    def _vertical_line(self, start, final_z, axis):
        """Follow a vertical line at the original X/Y with the requested axis."""
        model = self.model
        xyz = model.fk(start)[:3, 3]
        count = max(6, int(np.ceil(abs(final_z - xyz[2]) / .002)))
        states = [start]
        for z in np.linspace(xyz[2], final_z, count + 1)[1:]:
            point = np.r_[xyz[:2], z]
            previous = states[-1]
            result = None
            if np.array_equal(axis, AXES["vertical"]):
                try:
                    result = model.down_pose(point, start[0], previous[1:])
                    result[-1] = start[-1]
                except RuntimeError:
                    pass
            if result is None:
                result = self._ik(point, axis, previous, fixed_rail=True)
            if (result is None or np.max(np.abs(result[1:] - previous[1:])) > np.radians(5)
                    or not model.edge(previous, result, 0)):
                raise PlanningError("수직 이탈 또는 접근 구간이 관절·충돌 검사를 통과하지 못했습니다.")
            states.append(result)
        return states

    def _travel(self, start, end):
        model = self.model
        if model.edge(start, end, TRAVEL_CLEARANCE):
            return [start, end]

        # Find one intermediate pose at the current rail position. Sorting by
        # the arm travel keeps the common short paths near the current posture.
        q0, q1 = np.degrees(start[1:]), np.degrees(end[1:])
        poses = []
        for j1, j2, j3, j4, j5 in product((q0[0], q1[0], 17), (30, 50, 70, 90),
                                           (-35, -40, -60, -90, -120), (0, 40, q0[3]),
                                           (-55, -40, -20, 0, 25)):
            q = np.array([j1, j2, j3, j4, j5, q0[5]])
            cost = np.linalg.norm(q - q0) + np.linalg.norm(q - q1)
            poses.append((cost, np.r_[start[0], np.radians(q)]))
        for _, via in sorted(poses, key=lambda item: item[0])[:100]:
            if (model.valid(via, TRAVEL_CLEARANCE) and model.edge(start, via, TRAVEL_CLEARANCE)
                    and model.edge(via, end, TRAVEL_CLEARANCE)):
                return [start, via, end]
        return None

    def plan(self, rail_mm, joint_deg, target_mm, direction, *, next_goal=None):
        started = perf_counter()
        model = self.model
        model.checks = 0
        target = np.asarray(target_mm, dtype=float) / 1000
        start = np.r_[rail_mm / 1000, np.radians(joint_deg)]
        axis = AXES[direction]
        if (target.shape != (3,) or not np.isfinite(target).all() or not (0 <= target[0] <= 1.58)
                or not .02 <= target[1] <= .54 or not 0 <= target[2] <= .62):
            raise PlanningError("목표 좌표가 트레일러 모델 범위를 벗어났습니다.")
        if start.shape != (7,) or not np.isfinite(start).all() or not model.valid(start, 0):
            raise PlanningError("현재 자세가 관절 한계 또는 참고 모델의 충돌 조건을 충족하지 않습니다.")
        floor_approach = direction == "vertical" and target[2] < .02
        if not floor_approach and target[2] < TRAVEL_CLEARANCE + (.014 if direction == "horizontal" else 0):
            raise PlanningError("컵이 바닥에 너무 가까운 목표입니다. 수평 컵은 Z를 29 mm 이상으로 지정하세요.")

        pose = model.fk(start)
        if np.linalg.norm(pose[:3, 3] - target) < .0005 and pose[:3, 2] @ axis >= np.cos(np.radians(.5)):
            return None
        lift = None
        ready = start
        if not model.valid(start, TRAVEL_CLEARANCE):
            # Lift only as far as needed. Some floor poses are close to their
            # maximum vertical reach with the rail fixed.
            tilted_rim = .014 * np.sqrt(max(0, 1 - pose[2, 2] ** 2))
            lift = self._vertical_line(start, TRAVEL_CLEARANCE + .002 + tilted_rim, pose[:3, 2])
            ready = lift[-1]
        approach = target + ([0, 0, .020] if floor_approach else [0, 0, 0])
        for goal in self._goal_candidates(approach, axis, ready):
            # Tiny rail changes are below positioning resolution; seek a fixed-rail solution instead.
            if 0 < abs(goal[0] - ready[0]) < .0005:
                goal = self._ik(approach, axis, np.r_[ready[0], goal[1:]], fixed_rail=True)
            if goal is None or not model.valid(goal, TRAVEL_CLEARANCE):
                continue
            route = self._travel(ready, goal)
            if route is None:
                continue
            descent = None
            if floor_approach:
                try:
                    descent = self._vertical_line(goal, target[2], axis)
                except PlanningError:
                    continue
            if next_goal is not None:
                end = descent[-1] if descent else goal
                checks_so_far = model.checks
                try:
                    self.plan(end[0] * 1000, np.degrees(end[1:]), *next_goal)
                except PlanningError:
                    continue
                finally:
                    model.checks += checks_so_far
            stages = []
            if lift:
                stages.append((lift, "바닥에서 수직 이탈", 0, CONTACT_CAP))
            for a, b in zip(route[:-1], route[1:]):
                stages.append(([a, b], "목표 방향으로 자세 정렬 및 이동", TRAVEL_CLEARANCE, TCP_CAP))
            if descent:
                stages.append((descent, "컵을 수직 아래로 유지하며 하강", 0, CONTACT_CAP))
            return self._timed_plan(stages, target, axis, direction, started)
        if next_goal is not None:
            raise PlanningError("현재 목표에 도착한 뒤 다음 목표까지 이어지는 경로를 찾지 못했습니다.")
        raise PlanningError("이 목표에서 컵 방향과 모델 충돌 조건을 만족하는 경로를 찾지 못했습니다.")

    def _timed_plan(self, stages, target, axis, direction, started):
        points, segments = [], []
        clock = 0.0
        for nodes, label, clearance, tcp_cap in stages:
            states = np.asarray(nodes)
            rail_distance = abs(states[-1, 0] - states[0, 0]) * 1000
            if rail_distance:
                # The rail controller takes one trapezoidal MOVE. Arm joints
                # vary linearly with the measured rail position in this stage.
                u = np.linspace(0, 1, max(41, int(np.ceil(rail_distance / 2)) + 1))
                states = states[0] + u[:, None] * (states[-1] - states[0])
                progress = u
            else:
                u = np.linspace(0, 1, max(41, len(nodes) * 6))
                progress = u**3 * (10 - 15 * u + 6 * u**2)
                knot = np.linspace(0, 1, len(nodes))
                states = np.column_stack([np.interp(progress, knot, states[:, j]) for j in range(7)])
            xyz = np.array([self.model.fk(state)[:3, 3] * 1000 for state in states])
            q_deg = np.degrees(states[:, 1:])
            joint_rate = np.max(np.abs(np.diff(q_deg, axis=0) / np.diff(u)[:, None]))
            tcp_rate = np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(u))
            duration = max(joint_rate / ARM_CAP, tcp_rate / tcp_cap, .25)
            segment = {"name": label, "start_s": clock, "floor_clearance_m": clearance}
            if rail_distance:
                # Normalized path rates bound rail speed when the arm follows r.
                speed_limit = min(RAIL_CAP, rail_distance / duration)
                profile = rail_profile_for_limits(rail_distance, speed_limit, RAIL_ACCEL)
                segment["rail_profile"] = profile
                duration = profile["duration_s"]
                offsets = [rail_time(profile, f * rail_distance) for f in progress]
            else:
                offsets = u * duration
            for i, (offset, state, position, joints) in enumerate(zip(offsets, states, xyz, q_deg)):
                if not self.model.valid(state, clearance):
                    raise PlanningError("보간 경로가 참고 모델 충돌 검사를 통과하지 못했습니다.")
                if points and i == 0:
                    continue
                points.append({"t": clock + float(offset), "rail_mm": state[0] * 1000,
                               "q_deg": joints.tolist(), "tcp_mm": position.tolist(), "stage": label})
            clock += duration
            segment["end_s"] = clock
            segments.append(segment)
        final = self.model.fk(states[-1])
        if np.linalg.norm(final[:3, 3] - target) > .0001 or final[:3, 2] @ axis < np.cos(np.radians(.1)):
            raise PlanningError("경로 끝의 좌표 또는 컵 방향이 목표를 벗어났습니다.")
        return {"motion_type": "tcp_sequence_leg", "target_mm": (target * 1000).tolist(),
                "target_axis_cf": axis.tolist(), "direction": direction, "config_used": self.model.c,
                "initial_rail_mm": points[0]["rail_mm"], "final_rail_mm": points[-1]["rail_mm"],
                "initial_joint_deg": points[0]["q_deg"], "segments": segments, "points": points,
                "duration_s": clock, "planning_s": perf_counter() - started,
                "collision_samples": self.model.checks}
