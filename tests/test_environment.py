from __future__ import annotations

import math
import unittest

import numpy as np

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.result import TerminationReason
from mouse_cat.env.simulator import MouseCatEnv


def contact_config(**overrides) -> GameConfig:
    values = dict(
        radius=1.0,
        dt=1.0,
        max_time=3.0,
        capture_angle=0.05,
        mouse_max_speed=1.0,
        mouse_max_acceleration=2.0,
        cat_max_angular_speed=1.0,
        initial_mouse_position=(0.9, 0.0),
        initial_mouse_velocity=(0.2, 0.0),
        initial_cat_angle=0.0,
    )
    values.update(overrides)
    return GameConfig(**values)


class EnvironmentTests(unittest.TestCase):
    def test_capture_uses_interpolated_contact_time(self) -> None:
        env = MouseCatEnv(contact_config(initial_cat_angle=-0.1))
        output = env.step(MouseAction((0.0, 0.0)), CatAction(0.2))
        self.assertTrue(output.terminated)
        self.assertEqual(output.result.reason, TerminationReason.MOUSE_CAPTURED)
        self.assertAlmostEqual(output.result.terminal_time, 0.5)
        self.assertAlmostEqual(output.result.cat_angle, 0.0)
        self.assertAlmostEqual(output.result.angular_separation, 0.0)
        self.assertAlmostEqual(np.linalg.norm(output.state.mouse.position), 1.0)

    def test_mouse_escapes_when_cat_is_far_from_contact(self) -> None:
        env = MouseCatEnv(contact_config(initial_cat_angle=math.pi))
        output = env.step(MouseAction((0.0, 0.0)), CatAction(0.0))
        self.assertEqual(output.result.reason, TerminationReason.MOUSE_ESCAPED)
        self.assertEqual(output.result.winner, "mouse")
        self.assertEqual(output.mouse_reward, 1.0)

    def test_time_limit_is_terminal_cat_win(self) -> None:
        config = GameConfig(
            dt=0.2,
            max_time=0.3,
            mouse_max_speed=0.1,
            mouse_max_acceleration=0.1,
        )
        env = MouseCatEnv(config)
        action = MouseAction((0.0, 0.0))
        cat_action = CatAction(0.0)
        first = env.step(action, cat_action)
        self.assertFalse(first.terminated)
        second = env.step(action, cat_action)
        self.assertTrue(second.terminated)
        self.assertAlmostEqual(second.state.time, 0.3)
        self.assertEqual(second.result.reason, TerminationReason.TIME_LIMIT)

    def test_observation_does_not_expose_mutable_state(self) -> None:
        env = MouseCatEnv()
        observed_position = env.observations.cat.observed_mouse.position
        with self.assertRaises(ValueError):
            observed_position[0] = 123.0
        self.assertAlmostEqual(env.state.mouse.position[0], 0.0)

    def test_stepping_after_termination_raises(self) -> None:
        env = MouseCatEnv(contact_config(initial_cat_angle=math.pi))
        env.step(MouseAction((0.0, 0.0)), CatAction(0.0))
        with self.assertRaises(RuntimeError):
            env.step(MouseAction((0.0, 0.0)), CatAction(0.0))


if __name__ == "__main__":
    unittest.main()

