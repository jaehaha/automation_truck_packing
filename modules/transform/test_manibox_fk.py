"""Offline FK regression checks. These do not validate physical calibration."""
import unittest

import numpy as np

from manibox_fk import forward_kinematics, pose_matrix


class ManiBoxFKTest(unittest.TestCase):
    def test_measured_height_and_design_base_position(self):
        result = forward_kinematics(np.zeros(6), 0.59)
        np.testing.assert_allclose(result["base"][:3, 3], [.8, .28, .62])
        np.testing.assert_allclose(result["base"][:3, :3], np.diag([1, -1, -1]), atol=1e-15)

    def test_flange_against_manufacturer_reference_pose(self):
        # piper_sdk 0.6.2, dh_is_offset=1, actual-angle record from handoff.
        q = np.radians([41.4, 98.8, -133.1, -13.3, 63.3, -155.9])
        result = forward_kinematics(q, .59)
        sdk_position_m = np.array([269.80969545405554, 212.93652742661584, 536.6826548970702]) / 1000
        sdk_rpy = np.radians([-151.96440347961058, -63.90869952548289, -2.150764909670466])
        expected = result["base"] @ pose_matrix(sdk_position_m, sdk_rpy)
        np.testing.assert_allclose(result["flange"], expected, atol=1e-12)

    def test_rail_moves_all_points_in_frame_x(self):
        q = np.radians([20, 75, -110, 15, 35, -60])
        a, b = forward_kinematics(q, .1), forward_kinematics(q, .9)
        for key in ("base", "flange", "tcp"):
            np.testing.assert_allclose(b[key][:3, 3] - a[key][:3, 3], [.8, 0, 0], atol=1e-14)
            np.testing.assert_allclose(b[key][:3, :3], a[key][:3, :3])

    def test_tool_extension_rotates_with_flange(self):
        q = np.radians([41.4, 98.8, -133.1, -13.3, 63.3, -155.9])
        result = forward_kinematics(q)
        delta = result["tcp"][:3, 3] - result["flange"][:3, 3]
        np.testing.assert_allclose(delta, .16 * result["flange"][:3, 2], atol=1e-14)
        self.assertAlmostEqual(np.linalg.norm(delta), .16)

    def test_invalid_feedback_is_rejected(self):
        for q, rail in (([0] * 5, 0), ([float("nan")] * 6, 0), ([0] * 6, -.01), ([0] * 6, 1.01)):
            with self.subTest(q=q, rail=rail), self.assertRaises(ValueError):
                forward_kinematics(q, rail)


if __name__ == "__main__":
    unittest.main()
