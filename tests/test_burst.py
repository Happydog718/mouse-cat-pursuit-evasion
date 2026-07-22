from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
import torch

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import CatBurstConfig, GameConfig
from mouse_cat.core.result import TerminationReason
from mouse_cat.core.state import CatMode, CatState
from mouse_cat.dynamics.integrator import integrate_cat
from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.learning.checkpoint import load_checkpoint_models
from mouse_cat.learning.config import SelfPlayConfig
from mouse_cat.learning.models import ActorCritic
from mouse_cat.learning.trainer import SelfPlayTrainer
from mouse_cat.learning.vector_env import VectorMouseCatEnv


def burst_config(**overrides: float | bool) -> CatBurstConfig:
    values = dict(
        enabled=True,
        burst_speed_multiplier=1.6,
        burst_duration=0.2,
        weak_speed_multiplier=0.55,
        weak_duration=0.3,
        cooldown_duration=0.4,
    )
    values.update(overrides)
    return CatBurstConfig(**values)


class CatBurstTests(unittest.TestCase):
    def test_mode_machine_splits_one_step_exactly(self) -> None:
        game = GameConfig(cat_max_angular_speed=1.0, cat_burst=burst_config())
        state = CatState(0.0, burst_available=True)
        result = integrate_cat(state, CatAction(10.0, True), game, 1.0)

        expected_angle = 1.6 * 0.2 + 0.55 * 0.3 + 1.0 * 0.5
        self.assertAlmostEqual(result.state.angle, expected_angle)
        self.assertEqual(result.state.mode, CatMode.NORMAL)
        self.assertFalse(result.state.burst_available)
        self.assertTrue(result.burst_activated)
        self.assertTrue(result.angular_velocity_clipped)
        np.testing.assert_allclose(result.mode_durations, (0.1, 0.2, 0.3, 0.4))

    def test_burst_is_one_use_and_repeated_request_is_invalid(self) -> None:
        game = GameConfig(cat_burst=burst_config())
        first = integrate_cat(
            CatState(0.0, burst_available=True), CatAction(0.0, True), game, 1.0
        )
        second = integrate_cat(first.state, CatAction(0.0, True), game, 0.1)
        self.assertFalse(second.burst_activated)
        self.assertTrue(second.invalid_burst_request)
        self.assertEqual(second.state.mode, CatMode.NORMAL)

    def test_velocity_is_right_continuous_at_exact_mode_boundary(self) -> None:
        game = GameConfig(cat_max_angular_speed=1.0, cat_burst=burst_config())
        result = integrate_cat(
            CatState(0.0, burst_available=True), CatAction(1.6, True), game, 0.2
        )
        self.assertEqual(result.state.mode, CatMode.WEAK)
        self.assertAlmostEqual(result.state.angular_velocity, 0.55)

    def test_disabled_burst_preserves_legacy_motion(self) -> None:
        game = GameConfig(cat_max_angular_speed=0.8)
        result = integrate_cat(
            CatState(0.0), CatAction(5.0, activate_burst=True), game, 0.5
        )
        self.assertAlmostEqual(result.state.angle, 0.4)
        self.assertEqual(result.state.mode, CatMode.NORMAL)
        self.assertFalse(result.state.burst_available)

    def test_shore_contact_uses_piecewise_cat_motion(self) -> None:
        game = GameConfig(
            radius=1.0,
            dt=1.0,
            max_time=2.0,
            capture_angle=1e-6,
            mouse_max_speed=1.0,
            mouse_max_acceleration=2.0,
            cat_max_angular_speed=1.0,
            initial_mouse_position=(0.9, 0.0),
            initial_mouse_velocity=(0.2, 0.0),
            initial_cat_angle=-0.5375,
            cat_burst=burst_config(burst_duration=0.25, weak_duration=0.5),
        )
        env = MouseCatEnv(game)
        output = env.step(MouseAction((0.0, 0.0)), CatAction(1.6, True))
        self.assertEqual(output.result.reason, TerminationReason.MOUSE_CAPTURED)
        self.assertAlmostEqual(output.result.terminal_time, 0.5)
        self.assertAlmostEqual(output.result.cat_angle, 0.0)
        self.assertEqual(output.state.cat.mode, CatMode.WEAK)
        self.assertAlmostEqual(output.state.cat.mode_time_remaining, 0.25)

    def test_mouse_observation_hides_private_burst_state(self) -> None:
        env = MouseCatEnv(GameConfig(cat_burst=burst_config()))
        observed = env.observations.mouse.observed_cat
        self.assertEqual(observed.mode, CatMode.NORMAL)
        self.assertFalse(hasattr(observed, "mode_time_remaining"))
        self.assertFalse(hasattr(observed, "burst_available"))

    def test_vector_inputs_action_mask_and_transition(self) -> None:
        game = GameConfig(dt=0.1, cat_burst=burst_config())
        training = SelfPlayConfig(
            device="cpu",
            num_envs=2,
            action_repeat=1,
            rollout_steps=2,
            iterations=1,
            ppo_epochs=1,
            minibatch_size=4,
            curriculum_iterations=1,
            evaluation_episodes=1,
        )
        env = VectorMouseCatEnv(game, training)
        mouse_obs, cat_obs, critic = env.observations()
        self.assertEqual(mouse_obs.shape, (2, 10))
        self.assertEqual(cat_obs.shape, (2, 15))
        self.assertEqual(critic.shape, (2, 13))
        np.testing.assert_array_equal(env.cat_action_mask(), np.ones((2, 1), bool))

        action = np.array([[1.0, 1.0], [-1.0, 0.0]])
        env.step(np.zeros((2, 2)), action)
        self.assertEqual(env.cat_mode[0], 1)
        self.assertFalse(env.cat_burst_available[0])
        self.assertAlmostEqual(env.cat_angular_velocity[0], 1.36)
        self.assertEqual(env.cat_mode[1], 0)
        np.testing.assert_array_equal(
            env.cat_action_mask(), np.array([[False], [True]])
        )

    def test_hybrid_actor_masks_binary_log_probability(self) -> None:
        model = ActorCritic(5, 5, 1, 16, -0.5, binary_action_size=1)
        observation = torch.zeros((2, 5))
        state = torch.zeros((2, 5))
        mask = torch.tensor([[True], [False]])
        action, log_probability, value = model.act(
            observation, state, binary_mask=mask
        )
        self.assertEqual(action.shape, (2, 2))
        self.assertEqual(log_probability.shape, (2,))
        self.assertEqual(value.shape, (2,))
        self.assertEqual(action[1, 1].item(), 0.0)
        evaluated, _, _ = model.evaluate_actions(
            observation, state, action, binary_mask=mask
        )
        torch.testing.assert_close(evaluated, log_probability)

    def test_one_burst_training_iteration_and_checkpoint_load(self) -> None:
        training = SelfPlayConfig(
            device="cpu",
            num_envs=4,
            action_repeat=2,
            rollout_steps=8,
            iterations=1,
            ppo_epochs=1,
            minibatch_size=16,
            hidden_size=16,
            curriculum_iterations=1,
            checkpoint_interval=1,
            evaluation_episodes=1,
            training_horizon_min=0.2,
            training_horizon_max=0.2,
        )
        output = Path("outputs") / "test" / "cat_burst"
        trainer = SelfPlayTrainer(
            GameConfig(dt=0.1, cat_burst=burst_config()), training, output
        )
        rows = trainer.train()
        self.assertEqual(len(rows), 1)
        _, _, _, cat, _ = load_checkpoint_models(
            output / "checkpoints" / "final.pt"
        )
        self.assertEqual(cat.binary_action_size, 1)

    def test_yaml_loads_burst_only_configuration(self) -> None:
        game = GameConfig.from_yaml("configs/burst_only.yaml")
        self.assertTrue(game.cat_burst.enabled)
        self.assertFalse(game.mouse_stamina.enabled)
        self.assertAlmostEqual(game.cat_burst.weak_speed_multiplier, 0.55)


if __name__ == "__main__":
    unittest.main()
