"""Metric and vertical sanity checks in a tilted room."""

import unittest

import numpy as np

from src.graph import alignment

CONFIG = dict(
    min_pixels=96,
    min_ratios=256,
    max_dispersion=0.25,
    plane_tolerance_m=0.05,
    min_fraction=0.5,
    max_up_angle=50,
    max_ceiling_angle=20,
)


class AlignmentTest(unittest.TestCase):
    def test_floor_and_scale(self):
        y, _ = np.indices((32, 32))
        # Camera pitched toward a floor 1.5 m below it.
        a = 0.6
        up = np.array([0, -np.cos(a), -np.sin(a)])
        depth = -1.5 / (up[1] * (y - 16) / 40 + up[2])
        intrinsic = np.array([[40, 0, 16], [0, 40, 16], [0, 0, 1]])
        pose = np.eye(4)[None]
        pose[0, :3, 3] = [1, 2, 3]
        geometry = dict(
            depth=depth[None] / 3,
            valid=np.ones((1, 32, 32), bool),
            T_world_from_camera=pose,
            K=intrinsic[None],
        )
        mask = np.ones((1, 32, 32), bool)
        detected = [{"detections": [{"tag": "floor"}]}]
        aligned = alignment.estimate(
            geometry, depth[None], [mask], detected, CONFIG
        )
        self.assertAlmostEqual(aligned.scale, 3)
        self.assertAlmostEqual(np.linalg.det(aligned.rotation), 1)
        self.assertAlmostEqual(aligned.cameras(pose)[0, 2, 3], 1.5, places=5)
        points = aligned.apply(np.stack([up, -up]))
        np.testing.assert_allclose(points[0] - points[1], [0, 0, 6], atol=1e-5)
        with self.assertRaises(alignment.AlignmentError):
            alignment.estimate(geometry, depth[None], [~mask], detected, CONFIG)

    def test_invalid_transforms_and_support(self):
        for scale, rotation in [(0, np.eye(3)), (1, np.diag([1, 1, -1]))]:
            with self.assertRaises(alignment.AlignmentError):
                alignment.Alignment(scale, rotation, np.zeros(3), {})
        with self.assertRaises(alignment.AlignmentError):
            alignment.plane(np.ones((100, 3)), np.zeros((1, 3)), CONFIG, 42)
        z = np.ones((2, 32, 32))
        with self.assertRaises(alignment.AlignmentError):
            alignment.metric_scale(
                dict(depth=z, valid=z > 0),
                z * np.array([1, 4])[:, None, None],
                CONFIG,
            )
