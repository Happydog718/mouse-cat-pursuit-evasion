from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
import torch

from mouse_cat.core.config import GameConfig
from mouse_cat.learning.config import SelfPlayConfig
from mouse_cat.learning.models import ActorCritic
from mouse_cat.learning.ppo import generalized_advantage_estimate
from mouse_cat.learning.trainer import SelfPlayTrainer
from mouse_cat.learning.vector_env import MOUSE_ESCAPED, VectorMouseCatEnv


class LearningTests(unittest.TestCase):
    def test_vector_environment_observations_and_zero_sum_reward(self) -> None:
        game = GameConfig(
            radius=1.0,
            dt=1.0,
            max_time=3.0,
            capture_angle=0.05,
            mouse_max_speed=1.0,
            mouse_max_acceleration=2.0,
            cat_max_angular_speed=1.0,
        )
        training = SelfPlayConfig(
            device="cpu",
            num_envs=1,
            action_repeat=1,
            rollout_steps=2,
            iterations=1,
            ppo_epochs=1,
            minibatch_size=2,
            curriculum_iterations=1,
            evaluation_episodes=1,
            progress_reward_scale=0.0,
        )
        env = VectorMouseCatEnv(game, training)
        env.mouse_position[0] = (0.9, 0.0)
        env.mouse_velocity[0] = (0.2, 0.0)
        env.cat_angle[0] = math.pi
        env.time[0] = 0.0
        mouse_obs, cat_obs, state = env.observations()
        self.assertEqual(mouse_obs.shape, (1, 6))
        self.assertEqual(cat_obs.shape, (1, 9))
        self.assertEqual(state.shape, (1, 8))

        output = env.step(np.zeros((1, 2)), np.zeros((1, 1)))
        self.assertTrue(output.done[0])
        self.assertAlmostEqual(output.mouse_reward[0], 1.0)
        self.assertAlmostEqual(output.cat_reward[0], -1.0)
        self.assertEqual(output.completed[0].reason, MOUSE_ESCAPED)
        self.assertAlmostEqual(output.completed[0].terminal_time, 0.5)

    def test_hidden_horizon_is_absent_from_actors_and_has_partial_reward(self) -> None:
        game = GameConfig(dt=1.0, max_time=3.0)
        training = SelfPlayConfig(
            device="cpu",
            num_envs=1,
            action_repeat=1,
            rollout_steps=2,
            iterations=1,
            ppo_epochs=1,
            minibatch_size=2,
            curriculum_iterations=1,
            evaluation_episodes=1,
            training_horizon_min=2.0,
            training_horizon_max=2.0,
            block_reward=0.5,
            progress_reward_scale=0.0,
            cat_tracking_reward_scale=0.0,
        )
        env = VectorMouseCatEnv(game, training)
        mouse_before, cat_before, critic_before = env.observations()
        env.time[0] = 1.0
        mouse_after, cat_after, critic_after = env.observations()
        np.testing.assert_array_equal(mouse_before, mouse_after)
        np.testing.assert_array_equal(cat_before, cat_after)
        self.assertFalse(np.array_equal(critic_before, critic_after))

        output = env.step(np.zeros((1, 2)), np.zeros((1, 1)))
        self.assertTrue(output.done[0])
        self.assertAlmostEqual(output.mouse_reward[0], -0.5)
        self.assertAlmostEqual(output.cat_reward[0], 0.5)

    def test_actor_critic_action_and_value_shapes(self) -> None:
        model = ActorCritic(7, 8, 2, 32, -0.5)
        observation = torch.zeros((5, 7))
        state = torch.zeros((5, 8))
        action, log_probability, value = model.act(observation, state)
        self.assertEqual(action.shape, (5, 2))
        self.assertEqual(log_probability.shape, (5,))
        self.assertEqual(value.shape, (5,))
        self.assertTrue(torch.all(action.abs() <= 1.0))

    def test_gae_stops_at_terminal_transition(self) -> None:
        rewards = torch.tensor([[0.0], [1.0]])
        values = torch.zeros_like(rewards)
        dones = torch.tensor([[0.0], [1.0]])
        advantage, returns = generalized_advantage_estimate(
            rewards, values, dones, torch.tensor([5.0]), 1.0, 1.0
        )
        torch.testing.assert_close(advantage, torch.tensor([[1.0], [1.0]]))
        torch.testing.assert_close(returns, advantage)

    def test_one_cpu_training_iteration(self) -> None:
        training = SelfPlayConfig(
            device="cpu",
            num_envs=4,
            action_repeat=2,
            rollout_steps=8,
            iterations=1,
            ppo_epochs=1,
            minibatch_size=16,
            hidden_size=32,
            curriculum_iterations=1,
            checkpoint_interval=1,
            evaluation_episodes=1,
        )
        output = Path("outputs") / "test" / "self_play"
        trainer = SelfPlayTrainer(GameConfig(), training, output)
        rows = trainer.train()
        self.assertEqual(len(rows), 1)
        self.assertTrue((output / "checkpoints" / "final.pt").exists())
        self.assertTrue((output / "training.csv").exists())


if __name__ == "__main__":
    unittest.main()
