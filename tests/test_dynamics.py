from __future__ import annotations

import unittest

import numpy as np

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.state import CatState, MouseState
from mouse_cat.dynamics.integrator import integrate_cat, integrate_mouse


class DynamicsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = GameConfig(
            mouse_max_speed=0.5,
            mouse_max_acceleration=1.0,
            cat_max_angular_speed=0.8,
        )

    def test_mouse_acceleration_and_speed_are_clipped(self) -> None:
        state = MouseState((0.0, 0.0), (0.49, 0.0))
        result = integrate_mouse(state, MouseAction((10.0, 0.0)), self.config, 1.0)
        self.assertTrue(result.acceleration_clipped)
        self.assertTrue(result.velocity_clipped)
        self.assertLessEqual(np.linalg.norm(result.state.velocity), 0.5 + 1e-12)

    def test_cat_command_is_clipped(self) -> None:
        result = integrate_cat(CatState(0.0), CatAction(5.0), self.config, 0.5)
        self.assertTrue(result.angular_velocity_clipped)
        self.assertAlmostEqual(result.state.angular_velocity, 0.8)
        self.assertAlmostEqual(result.state.angle, 0.4)


if __name__ == "__main__":
    unittest.main()

