"""Timing utilities for the reviewed ManiBox test; no hardware imports."""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
import math

import numpy as np


def trapezoid(distance_mm, duration_s, ramp_s=1.0):
    if distance_mm <= 0 or duration_s <= 0:
        raise ValueError("Positive rail distance and duration are required")
    ramp = min(ramp_s, duration_s / 4)
    speed = distance_mm / (duration_s - ramp)
    return {"distance_mm": float(distance_mm), "duration_s": float(duration_s),
            "ramp_s": ramp, "speed_mm_s": speed, "accel_mm_s2": speed / ramp}


def rail_profile_for_limits(distance_mm, speed_mm_s, accel_mm_s2):
    """Return the shortest symmetric rail profile under the given limits."""
    if not all(math.isfinite(value) and value > 0
               for value in (distance_mm, speed_mm_s, accel_mm_s2)):
        raise ValueError("Rail distance, speed and acceleration must be finite and positive")
    peak_speed = min(speed_mm_s, math.sqrt(distance_mm * accel_mm_s2))
    ramp_s = peak_speed / accel_mm_s2
    return {"distance_mm": float(distance_mm), "duration_s": distance_mm / peak_speed + ramp_s,
            "ramp_s": ramp_s, "speed_mm_s": peak_speed, "accel_mm_s2": accel_mm_s2}


def rail_distance(profile, seconds):
    t = float(np.clip(seconds, 0, profile["duration_s"]))
    a, v, ramp, total = (profile[k] for k in ("accel_mm_s2", "speed_mm_s", "ramp_s", "duration_s"))
    if t < ramp:
        return .5 * a * t * t
    if t > total - ramp:
        return profile["distance_mm"] - .5 * a * (total - t) ** 2
    return .5 * a * ramp * ramp + v * (t - ramp)


def rail_time(profile, distance_mm):
    d = float(np.clip(distance_mm, 0, profile["distance_mm"]))
    a, v, ramp, total = (profile[k] for k in ("accel_mm_s2", "speed_mm_s", "ramp_s", "duration_s"))
    end_ramp_distance = .5 * a * ramp * ramp
    if d < end_ramp_distance:
        return math.sqrt(2 * d / a)
    if d > profile["distance_mm"] - end_ramp_distance:
        return total - math.sqrt(2 * (profile["distance_mm"] - d) / a)
    return ramp + (d - end_ramp_distance) / v


class Motion:
    def __init__(self, data):
        self.data = data
        self.points = data["points"]
        self.times = np.array([p["t"] for p in self.points])
        self.q = np.array([p["q_deg"] for p in self.points])
        self.rail = np.array([p["rail_mm"] for p in self.points])
        if (not np.isfinite(self.times).all() or not np.isfinite(self.q).all()
                or not np.isfinite(self.rail).all() or not np.all(np.diff(self.times) > 0)
                or self.q.shape != (len(self.times), 6)):
            raise ValueError("Invalid or non-monotonic trajectory")

    def sample(self, seconds):
        t = float(np.clip(seconds, self.times[0], self.times[-1]))
        index = min(max(bisect_right(self.times, t) - 1, 0), len(self.times) - 2)
        weight = (t - self.times[index]) / (self.times[index + 1] - self.times[index])
        return (float(self.rail[index] * (1 - weight) + self.rail[index + 1] * weight),
                self.q[index] * (1 - weight) + self.q[index + 1] * weight)

    def rail_follow_q(self, measured_rail_mm):
        segment = self.data["segments"][1]
        r0, q0 = self.sample(segment["start_s"])
        r1, q1 = self.sample(segment["end_s"])
        fraction = float(np.clip((measured_rail_mm - r0) / (r1 - r0), 0, 1))
        return q0 + (q1 - q0) * fraction


def speed_report(plan):
    points = plan["points"]
    times = np.array([p["t"] for p in points])
    dt = np.diff(times)
    qv = np.diff(np.array([p["q_deg"] for p in points]), axis=0) / dt[:, None]
    rv = np.diff(np.array([p["rail_mm"] for p in points])) / dt
    tv = np.linalg.norm(np.diff(np.array([p["tcp_mm"] for p in points]), axis=0), axis=1) / dt
    if plan.get("return_to_start"):
        near_floor = times[:-1] < plan["segments"][0]["end_s"] - 1e-6
        key = "initial_lift_tcp_mm_s"
    else:
        near_floor = times[:-1] >= plan["segments"][2]["start_s"] - 1e-6
        key = "last_descent_tcp_mm_s"
    return {"joint_deg_s": float(np.abs(qv).max()), "rail_mm_s": float(np.abs(rv).max()),
            "tcp_mm_s": float(tv.max()), key: float(tv[near_floor].max())}


def reverse_plan(source, duration_s):
    """Reverse the checked outbound trajectory and its rail profile."""
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Return duration must be positive and finite")
    plan = retime_plan(source, 30)
    original_duration = plan["duration_s"]
    ratio = duration_s / original_duration
    labels = ("바닥에서 수직 이탈", "레일 0 mm로 복귀", "원래 관절 자세로 복귀")
    plan["segments"] = [
        {"name": label, "start_s": (original_duration - segment["end_s"]) * ratio,
         "end_s": (original_duration - segment["start_s"]) * ratio}
        for label, segment in zip(labels, reversed(plan["segments"]))
    ]
    plan["points"].reverse()
    plan["return_to_start"] = True
    for point in plan["points"]:
        point["t"] = (original_duration - point["t"]) * ratio
        index = bisect_right([segment["start_s"] for segment in plan["segments"]], point["t"]) - 1
        point["stage"] = labels[index]
    start, end = plan["points"][0], plan["points"][-1]
    end["t"] = plan["segments"][-1]["end_s"] = duration_s
    plan["duration_s"] = duration_s
    plan["initial_rail_mm"] = start["rail_mm"]
    plan["final_rail_mm"] = end["rail_mm"]
    plan["initial_joint_deg"] = start["q_deg"]
    plan["target_mm"] = end["tcp_mm"]
    plan["retiming"]["requested_duration_s"] = duration_s
    profile = plan["retiming"]["rail_profile"]
    profile["duration_s"] *= ratio
    profile["ramp_s"] *= ratio
    profile["speed_mm_s"] /= ratio
    profile["accel_mm_s2"] /= ratio**2
    plan["speed_caps"]["initial_lift_tcp_mm_s"] = plan["speed_caps"].pop("last_descent_tcp_mm_s")
    plan["speed_report"] = speed_report(plan)
    minimum = duration_s * max(speed / plan["speed_caps"][key]
                               for key, speed in plan["speed_report"].items())
    if duration_s + 1e-4 < minimum:
        raise ValueError(f"{duration_s:g}s 복귀는 기존 속도 한도 초과. 동일 경로·가감속 비율에는 최소 {minimum:.1f}s 필요")
    plan["title"] = "원래 자세로 복귀 · 검토 경로 역순"
    plan["notes"] = ["기존 경로를 역순으로 적용. 실물 추종 및 정착에 걸리는 시간은 별도."]
    return plan


def retime_plan(source, duration_s=30.0):
    if not math.isfinite(duration_s) or duration_s < 30:
        raise ValueError("This first real test requires a duration of at least 30 s")
    if len(source["segments"]) != 3:
        raise ValueError("Expected the three reviewed test stages")
    original = Motion(source)
    plan = deepcopy(source)
    factor = duration_s / source["duration_s"]
    old_segments = source["segments"]
    old_middle = old_segments[1]
    r0, q0 = original.sample(old_middle["start_s"])
    r1, q1 = original.sample(old_middle["end_s"])
    if abs(r0) > .001 or not 0 < r1 <= 1000 or abs(r1 - plan["final_rail_mm"]) > .001:
        raise ValueError("Rail stage must start at 0 and end at the reviewed positive rail position")
    profile = trapezoid(r1 - r0, (old_middle["end_s"] - old_middle["start_s"]) * factor)
    new_points = []
    for old in source["points"]:
        point = deepcopy(old)
        t = old["t"]
        if old_middle["start_s"] < t < old_middle["end_s"]:
            # Existing firmware accepts one MOVE while idle, not retargeting.
            # Preserve q(r), and use its acceleration-limited rail timing.
            expected = q0 + (q1 - q0) * (old["rail_mm"] - r0) / (r1 - r0)
            if np.abs(expected - old["q_deg"]).max() > 2e-5:
                raise ValueError("Rail and arm are not on the reviewed affine q(r) path")
            point["t"] = old_middle["start_s"] * factor + rail_time(profile, old["rail_mm"] - r0)
        else:
            point["t"] = t * factor
        if new_points and point["t"] <= new_points[-1]["t"] + 1e-9:
            if np.max(np.abs(np.array(point["q_deg"]) - new_points[-1]["q_deg"])) > 1e-5:
                raise ValueError("Retiming merged distinct configurations")
            continue
        new_points.append(point)
    plan["points"] = new_points
    plan["duration_s"] = float(duration_s)
    plan["points"][-1]["t"] = float(duration_s)
    for segment in plan["segments"]:
        segment["start_s"] *= factor
        segment["end_s"] *= factor
    plan["segments"][-1]["end_s"] = float(duration_s)
    plan["retiming"] = {"requested_duration_s": duration_s,
                        "source_duration_s": source["duration_s"],
                        "rail_profile": profile,
                        "arm_rail_sync": "arm q follows measured pulse-based rail position"}
    plan["speed_caps"] = {"joint_deg_s": 20, "rail_mm_s": 20, "tcp_mm_s": 60, "last_descent_tcp_mm_s": 12}
    plan["speed_report"] = speed_report(plan)
    for key, speed in plan["speed_report"].items():
        if speed > plan["speed_caps"][key] + .01:
            raise ValueError(f"Requested duration exceeds the test speed envelope: {key}={speed}")
    plan["notes"].append(f"{duration_s:g}초 기준 명령 시간표. 실제 피드백 추종 및 정착 시간에 따라 총 시간은 늘어나거나 중단될 수 있음.")
    return plan
