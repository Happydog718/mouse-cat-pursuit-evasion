from __future__ import annotations

import unittest

import numpy as np

from mouse_cat.core.config import GameConfig
from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.experiments.match import run_episode
from mouse_cat.policies.cat import InterceptCatPolicy
from mouse_cat.policies.mouse import RadialMousePolicy


class EpisodeTests(unittest.TestCase):
    def test_fixed_seed_reproduces_episode(self) -> None:
        config = GameConfig(max_time=8.0)

        def run():
            env = MouseCatEnv(config)
            return run_episode(
                env,
                RadialMousePolicy(config),
                InterceptCatPolicy(config),
                seed=17,
            )

        first = run()
        second = run()
        self.assertEqual(first.result, second.result)
        self.assertEqual(len(first.states), len(second.states))
        for left, right in zip(first.states, second.states):
            np.testing.assert_array_equal(left.mouse.position, right.mouse.position)
            self.assertEqual(left.cat.angle, right.cat.angle)

    def test_trace_contains_every_transition(self) -> None:
        config = GameConfig(max_time=8.0)
        env = MouseCatEnv(config)
        trace = run_episode(
            env,
            RadialMousePolicy(config),
            InterceptCatPolicy(config),
            seed=3,
        )
        self.assertIsNotNone(trace.result)
        self.assertEqual(len(trace.states), len(trace.transitions) + 1)
        self.assertTrue(trace.states[-1].terminated)


if __name__ == "__main__":
    unittest.main()

