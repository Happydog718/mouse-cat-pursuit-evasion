from __future__ import annotations

import math
import unittest

import numpy as np

from mouse_cat.core.geometry import (
    circular_distance,
    first_segment_circle_intersection,
    position_angle,
    signed_angular_difference,
    wrap_angle,
)


class GeometryTests(unittest.TestCase):
    def test_wrap_and_distance_across_branch_cut(self) -> None:
        a = math.pi - 0.1
        b = -math.pi + 0.1
        self.assertAlmostEqual(circular_distance(a, b), 0.2)
        self.assertAlmostEqual(circular_distance(a, b), circular_distance(b, a))
        self.assertAlmostEqual(signed_angular_difference(b, a), 0.2)
        self.assertGreaterEqual(wrap_angle(17.0), -math.pi)
        self.assertLess(wrap_angle(17.0), math.pi)

    def test_center_has_no_angle(self) -> None:
        self.assertIsNone(position_angle(np.zeros(2)))

    def test_first_segment_circle_intersection(self) -> None:
        fraction = first_segment_circle_intersection((0.0, 0.0), (2.0, 0.0), 1.0)
        self.assertIsNotNone(fraction)
        self.assertAlmostEqual(float(fraction), 0.5)
        self.assertIsNone(
            first_segment_circle_intersection((0.0, 0.0), (0.5, 0.0), 1.0)
        )


if __name__ == "__main__":
    unittest.main()

