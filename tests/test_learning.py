from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
import unittest

import numpy as np
import torch

from mouse_cat.core.config import GameConfig
from mouse_cat.learning.config import SelfPlayConfig
from mouse_cat.learning.models import ActorCritic
from mouse_cat.learning.ppo import RolloutTensors, generalized_advantage_estimate
from mouse_cat.learning.trainer import SelfPlayTrainer
from mouse_cat.learning.vector_env import (
    HORIZON_BLOCKED,
    MOUSE_CAPTURED,
    MOUSE_ESCAPED,
    VectorMouseCatEnv,
    safe_exit_potential,
)
from mouse_cat.experiments.seed_summary import (
    SeedEvaluationRow,
    summarize_seed_evaluations,
)


class LearningTests(unittest.TestCase):
    def test_learning_ablations_are_separate_from_default(self) -> None:
        self.assertAlmostEqual(SelfPlayConfig().gamma, 0.9995)
        self.assertAlmostEqual(SelfPlayConfig().gae_lambda, 0.97)
        ablation = SelfPlayConfig.from_yaml("configs/self_play_gamma1.yaml")
        self.assertEqual(ablation.gamma, 1.0)
        lambda_ablation = SelfPlayConfig.from_yaml("configs/self_play_lambda1.yaml")
        self.assertAlmostEqual(lambda_ablation.gamma, 0.9995)
        self.assertEqual(lambda_ablation.gae_lambda, 1.0)
        safe_exit = SelfPlayConfig.from_yaml("configs/self_play_safe_exit.yaml")
        self.assertAlmostEqual(safe_exit.gae_lambda, 0.97)
        self.assertAlmostEqual(safe_exit.safe_exit_reward_scale, 0.02)
        default_values = asdict(SelfPlayConfig.from_yaml("configs/self_play.yaml"))
        safe_exit_values = asdict(safe_exit)
        self.assertEqual(
            {
                name: (default_values[name], value)
                for name, value in safe_exit_values.items()
                if value != default_values[name]
            },
            {"safe_exit_reward_scale": (0.0, 0.02)},
        )
        for path, scale in (
            ("configs/self_play_safe_exit_005.yaml", 0.005),
            ("configs/self_play_safe_exit_010.yaml", 0.01),
        ):
            sweep_values = asdict(SelfPlayConfig.from_yaml(path))
            self.assertEqual(
                {
                    name: (default_values[name], value)
                    for name, value in sweep_values.items()
                    if value != default_values[name]
                },
                {"safe_exit_reward_scale": (0.0, scale)},
            )
        history = SelfPlayConfig.from_yaml("configs/self_play_history.yaml")
        self.assertAlmostEqual(history.gamma, 0.9995)
        self.assertAlmostEqual(history.historical_opponent_fraction, 0.30)

    def test_cat_speed_experiments_change_only_speed_ratio(self) -> None:
        baseline = asdict(GameConfig.from_yaml("configs/base.yaml"))
        for path, ratio in (
            ("configs/base_cat_ratio_3.yaml", 3.0),
            ("configs/base_cat_ratio_4.yaml", 4.0),
        ):
            experiment = asdict(GameConfig.from_yaml(path))
            self.assertEqual(
                {
                    name: (baseline[name], value)
                    for name, value in experiment.items()
                    if value != baseline[name]
                },
                {
                    "cat_max_angular_speed": (
                        baseline["cat_max_angular_speed"],
                        ratio * baseline["mouse_max_speed"] / baseline["radius"],
                    )
                },
            )

    def test_safe_exit_potential_is_center_safe_and_rewards_time_margin(self) -> None:
        game = GameConfig()
        center = np.zeros((2, 2))
        center_values = safe_exit_potential(
            center, np.array([0.0, math.pi / 2]), game, samples=64
        )
        self.assertTrue(np.all(np.isfinite(center_values)))
        np.testing.assert_allclose(center_values[0], center_values[1], atol=1e-12)

        position = np.array([[0.9, 0.0], [0.9, 0.0]])
        margins = safe_exit_potential(
            position, np.array([0.0, math.pi]), game, samples=64
        )
        self.assertGreater(margins[1], margins[0])

    def test_safe_exit_shaping_uses_zero_terminal_potential(self) -> None:
        game = GameConfig(
            dt=0.1,
            mouse_max_speed=1.0,
            mouse_max_acceleration=10.0,
        )
        training = SelfPlayConfig(
            device="cpu",
            num_envs=1,
            action_repeat=1,
            rollout_steps=2,
            iterations=1,
            ppo_epochs=1,
            minibatch_size=2,
            hidden_size=8,
            curriculum_iterations=1,
            checkpoint_interval=1,
            evaluation_episodes=1,
            training_horizon_min=10.0,
            training_horizon_max=10.0,
            progress_reward_scale=0.0,
            cat_tracking_reward_scale=0.0,
            safe_exit_reward_scale=0.02,
            mouse_time_cost_rate=0.0,
        )
        env = VectorMouseCatEnv(game, training)
        env.mouse_position[0] = (0.99, 0.0)
        env.mouse_velocity[0] = (1.0, 0.0)
        env.cat_angle[0] = math.pi
        potential_before = safe_exit_potential(
            env.mouse_position.copy(), env.cat_angle.copy(), game, samples=64
        )[0]
        step = env.step(np.zeros((1, 2)), np.zeros((1, 1)))
        self.assertTrue(step.done[0])
        self.assertEqual(step.completed[0].reason, MOUSE_ESCAPED)
        self.assertAlmostEqual(
            float(step.mouse_reward[0]),
            1.0 - training.safe_exit_reward_scale * potential_before,
            places=6,
        )

    def test_rollout_mask_keeps_only_current_policy_actions(self) -> None:
        values = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        rollout = RolloutTensors(
            observation=values[..., None],
            critic_state=values[..., None],
            action=values[..., None],
            old_log_probability=values,
            old_value=values,
            advantage=values,
            return_=values,
            valid=torch.tensor([[True, False], [False, True]]),
        ).flattened()
        torch.testing.assert_close(rollout.advantage, torch.tensor([0.0, 3.0]))
        self.assertEqual(rollout.observation.shape, (2, 1))

    def test_historical_pool_snapshots_and_samples_frozen_opponents(self) -> None:
        training = SelfPlayConfig(
            device="cpu",
            num_envs=32,
            action_repeat=1,
            rollout_steps=4,
            iterations=3,
            ppo_epochs=1,
            minibatch_size=128,
            hidden_size=16,
            curriculum_iterations=1,
            checkpoint_interval=3,
            evaluation_episodes=1,
            training_horizon_min=0.2,
            training_horizon_max=0.2,
            historical_opponent_fraction=0.3,
            historical_snapshot_interval=1,
            historical_pool_max_size=3,
        )
        output = Path("outputs") / "test" / "history_pool"
        trainer = SelfPlayTrainer(GameConfig(dt=0.1), training, output)
        rows = trainer.train()
        self.assertEqual(len(trainer.mouse_history), 3)
        self.assertEqual(len(trainer.cat_history), 3)
        self.assertGreater(rows[-1].mouse_history_opponent_fraction, 0.0)
        self.assertGreater(rows[-1].cat_history_opponent_fraction, 0.0)
        self.assertTrue((output / "opponent_pool" / "iteration_0001.pt").exists())

    def test_seed_evaluation_summary_uses_sample_standard_deviation(self) -> None:
        rows = [
            SeedEvaluationRow(seed, 96.0, "learned", "learned", 50, rate, 0.1, 0.9 - rate)
            for seed, rate in ((1, 0.6), (2, 0.8))
        ]
        summary = summarize_seed_evaluations(rows)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0].seeds, 2)
        self.assertEqual(summary[0].total_episodes, 100)
        self.assertAlmostEqual(summary[0].mean_escape_rate, 0.7)
        self.assertAlmostEqual(summary[0].std_escape_rate, math.sqrt(0.02))
        self.assertTrue(math.isnan(summary[0].mean_terminal_stamina))

    def test_seed_summary_aggregates_stamina_diagnostics(self) -> None:
        rows = [
            SeedEvaluationRow(
                seed=seed,
                horizon=48.0,
                mouse_policy="learned",
                cat_policy="learned",
                episodes=50,
                escape_rate=0.8,
                capture_rate=0.2,
                block_rate=0.0,
                mean_terminal_stamina=stamina,
                mean_minimum_stamina=stamina - 0.1,
                mean_exhausted_fraction=exhausted,
                mean_exhaustion_count=count,
            )
            for seed, stamina, exhausted, count in (
                (1, 0.4, 0.1, 0.2),
                (2, 0.6, 0.3, 0.4),
            )
        ]
        summary = summarize_seed_evaluations(rows)[0]
        self.assertAlmostEqual(summary.mean_terminal_stamina, 0.5)
        self.assertAlmostEqual(summary.mean_minimum_stamina, 0.4)
        self.assertAlmostEqual(summary.mean_exhausted_fraction, 0.2)
        self.assertAlmostEqual(summary.mean_exhaustion_count, 0.3)

    def test_seed_summary_aggregates_burst_diagnostics(self) -> None:
        rows = [
            SeedEvaluationRow(
                seed=seed,
                horizon=48.0,
                mouse_policy="learned",
                cat_policy="learned",
                episodes=50,
                escape_rate=0.5,
                capture_rate=0.5,
                block_rate=0.0,
                burst_use_rate=use,
                mean_burst_activation_time=activation,
                mean_cat_burst_fraction=0.1,
                mean_cat_weak_fraction=0.2,
            )
            for seed, use, activation in ((1, 0.6, 2.0), (2, 0.8, 4.0))
        ]
        summary = summarize_seed_evaluations(rows)[0]
        self.assertAlmostEqual(summary.mean_burst_use_rate, 0.7)
        self.assertAlmostEqual(summary.mean_burst_activation_time, 3.0)
        self.assertAlmostEqual(summary.mean_cat_burst_fraction, 0.1)
        self.assertAlmostEqual(summary.mean_cat_weak_fraction, 0.2)

    def test_vector_environment_observations_and_escape_reward(self) -> None:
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
            mouse_time_cost_rate=0.0,
        )
        env = VectorMouseCatEnv(game, training)
        env.mouse_position[0] = (0.9, 0.0)
        env.mouse_velocity[0] = (0.2, 0.0)
        env.cat_angle[0] = math.pi
        env.time[0] = 0.0
        mouse_obs, cat_obs, state = env.observations()
        self.assertEqual(mouse_obs.shape, (1, 6))
        self.assertEqual(cat_obs.shape, (1, 9))
        self.assertEqual(state.shape, (1, 7))

        output = env.step(np.zeros((1, 2)), np.zeros((1, 1)))
        self.assertTrue(output.done[0])
        self.assertAlmostEqual(output.mouse_reward[0], 1.0)
        self.assertAlmostEqual(output.cat_reward[0], -1.0)
        self.assertEqual(output.completed[0].reason, MOUSE_ESCAPED)
        self.assertAlmostEqual(output.completed[0].terminal_time, 0.5)

    def test_hidden_horizon_is_absent_from_all_network_inputs(self) -> None:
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
            mouse_block_penalty=1.0,
            cat_block_reward=0.0,
            mouse_time_cost_rate=0.1,
            progress_reward_scale=0.0,
            cat_tracking_reward_scale=0.0,
        )
        env = VectorMouseCatEnv(game, training)
        mouse_before, cat_before, critic_before = env.observations()
        env.time[0] = 1.0
        mouse_after, cat_after, critic_after = env.observations()
        np.testing.assert_array_equal(mouse_before, mouse_after)
        np.testing.assert_array_equal(cat_before, cat_after)
        np.testing.assert_array_equal(critic_before, critic_after)

        output = env.step(np.zeros((1, 2)), np.zeros((1, 1)))
        self.assertTrue(output.done[0])
        self.assertEqual(output.completed[0].reason, HORIZON_BLOCKED)
        self.assertEqual(output.completed[0].winner, "none")
        self.assertAlmostEqual(output.mouse_reward[0], -1.1)
        self.assertAlmostEqual(output.cat_reward[0], 0.0)

    def test_capture_and_waiting_rewards_are_not_mirrored(self) -> None:
        game = GameConfig(
            dt=1.0,
            capture_angle=0.05,
            mouse_max_speed=1.0,
            mouse_max_acceleration=2.0,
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
            cat_tracking_reward_scale=0.0,
            mouse_capture_penalty=1.1,
            mouse_time_cost_rate=0.1,
        )
        env = VectorMouseCatEnv(game, training)
        env.mouse_position[0] = (0.9, 0.0)
        env.mouse_velocity[0] = (0.2, 0.0)
        env.cat_angle[0] = 0.0
        output = env.step(np.zeros((1, 2)), np.zeros((1, 1)))
        self.assertEqual(output.completed[0].reason, MOUSE_CAPTURED)
        self.assertAlmostEqual(output.mouse_reward[0], -1.15)
        self.assertAlmostEqual(output.cat_reward[0], 1.0)

    def test_actor_critic_action_and_value_shapes(self) -> None:
        model = ActorCritic(7, 7, 2, 32, -0.5)
        observation = torch.zeros((5, 7))
        state = torch.zeros((5, 7))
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
