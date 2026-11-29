"""Read-only PiPER FK in the ManiBox floor frame. No hardware imports or commands.

The frame origin is the entrance/right corner at the floor-panel top. X is
inward, Y left, Z up. Installation assumptions live in the shared JSON config;
this module deliberately does not change the existing legacy transform.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).resolve().parents[2] / "pipeline/settings/manibox_fk_config.json"


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pose_matrix(xyz, rpy):
    """T with R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    t = np.eye(4)
    t[:3, :3] = rz @ ry @ rx
    t[:3, 3] = xyz
    return t


def mdh_matrix(a, alpha, d, theta):
    """Modified DH convention used by the installed manufacturer SDK."""
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -sa * d],
                     [st * sa, ct * sa, ca, ca * d],
                     [0, 0, 0, 1]])


def forward_kinematics(joint_rad, rail_m=0.0, config=None):
    """Return base, flange and TCP 4x4 transforms in the floor frame (m).

    joint_rad must contain actual joint feedback for an actual-state estimate.
    Joint limits/collision checks are separate from forward kinematics. Rail
    inputs outside the configured nominal range are rejected.
    """
    c = load_config() if config is None else config
    q = np.asarray(joint_rad, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all() or not np.isfinite(rail_m):
        raise ValueError("joint_rad must be six finite radians and rail_m must be finite")
    lo, hi = c["rail"]["range_m"]
    if not lo <= rail_m <= hi:
        raise ValueError(f"rail_m outside nominal range [{lo}, {hi}]")
    xyz = np.array(c["mount"]["base_at_rail_zero_m"]) + rail_m * np.array(c["rail"]["axis_cf"])
    base = pose_matrix(xyz, c["mount"]["rpy_rad"])
    k = c["kinematics"]
    arm = np.eye(4)
    links = []
    for i in range(6):
        arm = arm @ mdh_matrix(k["a_m"][i], k["alpha_rad"][i], k["d_m"][i],
                               q[i] + k["theta_offset_rad"][i])
        links.append((base @ arm).copy())
    flange = base @ arm
    tool = pose_matrix(c["tool"]["translation_m"], c["tool"]["rpy_rad"])
    return {"base": base, "flange": flange, "tcp": flange @ tool, "links": links}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline FK only; no hardware connection")
    parser.add_argument("--rail-mm", type=float, default=0)
    parser.add_argument("--joints-deg", nargs=6, type=float, default=[0] * 6)
    args = parser.parse_args()
    result = forward_kinematics(np.radians(args.joints_deg), args.rail_mm / 1000)
    print(json.dumps({key: value.tolist() for key, value in result.items() if key != "links"}, indent=2))
