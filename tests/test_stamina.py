from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import GameConfig, MouseStaminaConfig
from mouse_cat.core.state import MouseState
from mouse_cat.dynamics.integrator import integrate_mouse
from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.learning.config import SelfPlayConfig
from mouse_cat.learning.trainer import SelfPlayTrainer
from mouse_cat.learning.vector_env import VectorMouseCatEnv


def stamina_config(**overrides: float | bool) -> GameConfig:
    values = {
        "enabled": True,
        "initial_stamina": 1.0,
        "restart_threshold": 0.2,
        "recovery_rate": 1.0,
        "speed_cost_rate": 0.0,
        "speed_cost_exponent": 3.0,
        "acceleration_cost_rate": 2.0,
        "turning_cost_rate": 0.0,
        "exhausted_drag_rate": 2.0,
    }
    values.update(overrides)
    return GameConfig(
        dt=0.1,
        max_time=10.0,
        mouse_max_speed=1.0,
        mouse_max_acceleration=1.0,
        mouse_stamina=MouseStaminaConfig(**values),
    )


class StaminaTests(unittest.TestCase):
    def test_yaml_loads_nested_stamina_configuration(self) -> None:
        config = GameConfig.from_yaml("configs/stamina.yaml")
        self.assertTrue(config.mouse_stamina.enabled)
        self.assertAlmostEqual(config.mouse_stamina.restart_threshold, 0.15)
        with self.assertRaises(ValueError):
            MouseStaminaConfig(restart_threshold=1.1)

    def test_cost_sweep_configs_change_only_cost_rates(self) -> None:
        baseline = GameConfig.from_yaml("configs/stamina.yaml")
        for path, multiplier in (
            ("configs/stamina_cost_2x.yaml", 2.0),
            ("configs/stamina_cost_3x.yaml", 3.0),
            ("configs/stamina_cost_4x.yaml", 4.0),
        ):
            experiment = GameConfig.from_yaml(path)
            self.assertEqual(
                replace(
                    experiment,
                    mouse_stamina=replace(
                        experiment.mouse_stamina,
                        speed_cost_rate=baseline.mouse_stamina.speed_cost_rate,
                        acceleration_cost_rate=(
                            baseline.mouse_stamina.acceleration_cost_rate
                        ),
                        turning_cost_rate=baseline.mouse_stamina.turning_cost_rate,
                    ),
                ),
                baseline,
            )
            self.assertAlmostEqual(
                experiment.mouse_stamina.speed_cost_rate,
                multiplier * baseline.mouse_stamina.speed_cost_rate,
            )
            self.assertAlmostEqual(
                experiment.mouse_stamina.acceleration_cost_rate,
                multiplier * baseline.mouse_stamina.acceleration_cost_rate,
            )
            self.assertAlmostEqual(
                experiment.mouse_stamina.turning_cost_rate,
                multiplier * baseline.mouse_stamina.turning_cost_rate,
            )

    def test_disabled_stamina_preserves_legacy_motion(self) -> None:
        config = GameConfig(mouse_max_speed=0.5, mouse_max_acceleration=1.0)
        state = MouseState((0.0, 0.0), (0.1, 0.0), stamina=0.3)
        step = integrate_mouse(state, MouseAction((0.0, 0.4)), config, 0.25)
        np.testing.assert_allclose(step.state.velocity, (0.1, 0.1))
        self.assertEqual(step.state.stamina, 0.3)
        self.assertFalse(step.state.exhausted)
        np.testing.assert_array_equal(step.passive_acceleration, (0.0, 0.0))

    def test_speed_cost_is_nonlinear_and_rest_recovers(self) -> None:
        config = stamina_config(
            recovery_rate=0.5,
            speed_cost_rate=0.8,
            acceleration_cost_rate=0.0,
        )
        slow = integrate_mouse(
            MouseState((0.0, 0.0), (0.5, 0.0)),
            MouseAction((0.0, 0.0)),
            config,
            0.1,
        )
        fast = integrate_mouse(
            MouseState((0.0, 0.0), (1.0, 0.0)),
            MouseAction((0.0, 0.0)),
            config,
            0.1,
        )
        self.assertAlmostEqual(1.0 - slow.state.stamina, 0.01)
        self.assertAlmostEqual(1.0 - fast.state.stamina, 0.08)
        self.assertAlmostEqual(slow.speed_cost, 0.01)
        self.assertAlmostEqual(fast.speed_cost, 0.08)

        resting = integrate_mouse(
            MouseState((0.0, 0.0), (0.0, 0.0), stamina=0.25),
            MouseAction((0.0, 0.0)),
            config,
            0.1,
        )
        self.assertGreater(resting.state.stamina, 0.25)

    def test_turning_has_an_extra_energy_cost(self) -> None:
        config = stamina_config(
            recovery_rate=0.1,
            acceleration_cost_rate=0.2,
            turning_cost_rate=0.8,
        )
        state = MouseState((0.0, 0.0), (0.5, 0.0))
        straight = integrate_mouse(state, MouseAction((0.0, 0.0)), config, 0.1)
        turning = integrate_mouse(state, MouseAction((0.0, 0.5)), config, 0.1)
        self.assertLess(turning.state.stamina, straight.state.stamina)
        self.assertGreater(turning.turning_cost, 0.0)

    def test_exhaustion_disables_thrust_but_does_not_zero_velocity(self) -> None:
        config = stamina_config()
        almost_empty = MouseState(
            (0.0, 0.0), (0.0, 0.0), stamina=0.01, exhausted=False
        )
        depleted = integrate_mouse(
            almost_empty, MouseAction((1.0, 0.0)), config, 0.1
        )
        self.assertTrue(depleted.state.exhausted)
        self.assertEqual(depleted.state.stamina, 0.0)
        self.assertAlmostEqual(depleted.state.velocity[0], 0.1)

        coasting = integrate_mouse(
            depleted.state, MouseAction((1.0, 0.0)), config, 0.1
        )
        np.testing.assert_array_equal(coasting.acceleration, (0.0, 0.0))
        self.assertGreater(coasting.state.velocity[0], 0.0)
        self.assertLess(coasting.state.velocity[0], depleted.state.velocity[0])

        state = coasting.state
        for _ in range(100):
            state = integrate_mouse(
                state, MouseAction((0.0, 0.0)), config, 0.1
            ).state
            if not state.exhausted:
                break
        self.assertFalse(state.exhausted)
        self.assertGreaterEqual(
            state.stamina, config.mouse_stamina.restart_threshold
        )
        restarted = integrate_mouse(state, MouseAction((1.0, 0.0)), config, 0.1)
        self.assertGreater(restarted.acceleration[0], 0.0)

    def test_center_direction_changes_remain_finite(self) -> None:
        config = stamina_config(turning_cost_rate=1.0)
        state = MouseState((0.0, 0.0), (0.0, 0.0))
        for index in range(100):
            angle = index * np.pi / 2
            action = MouseAction((np.cos(angle), np.sin(angle)))
            state = integrate_mouse(state, action, config, 0.01).state
        self.assertTrue(np.all(np.isfinite(state.position)))
        self.assertTrue(np.all(np.isfinite(state.velocity)))
        self.assertTrue(np.isfinite(state.stamina))
        self.assertGreaterEqual(state.stamina, 0.0)

    def test_environment_reset_uses_configured_initial_stamina(self) -> None:
        config = stamina_config(initial_stamina=0.0)
        env = MouseCatEnv(config)
        self.assertEqual(env.state.mouse.stamina, 0.0)
        self.assertTrue(env.state.mouse.exhausted)
        self.assertFalse(hasattr(env.observations.cat.observed_mouse, "stamina"))

    def test_shore_contact_uses_contact_time_stamina(self) -> None:
        config = stamina_config(
            recovery_rate=0.0,
            speed_cost_rate=1.0,
            acceleration_cost_rate=0.0,
            exhausted_drag_rate=0.0,
        )
        config = GameConfig.from_mapping(
            {
                **config.to_dict(),
                "dt": 1.0,
                "initial_mouse_position": (0.9, 0.0),
                "initial_mouse_velocity": (0.2, 0.0),
                "initial_cat_angle": np.pi,
            }
        )
        env = MouseCatEnv(config)
        output = env.step(MouseAction((0.0, 0.0)), CatAction(0.0))
        self.assertTrue(output.terminated)
        self.assertAlmostEqual(output.state.time, 0.5)
        # speed ratio 0.2, cubic cost 0.008, integrated for 0.5 time units.
        self.assertAlmostEqual(output.state.mouse.stamina, 0.996)
        self.assertAlmostEqual(env.trace.transitions[-1].mouse_speed_cost, 0.004)

    def test_vector_environment_matches_resource_dynamics_and_inputs(self) -> None:
        game = stamina_config(initial_stamina=0.7)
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
            evaluation_episodes=1,
            training_horizon_min=10.0,
            training_horizon_max=10.0,
        )
        env = VectorMouseCatEnv(game, training)
        env.mouse_position[0] = (0.0, 0.0)
        env.mouse_velocity[0] = (0.2, 0.0)
        env.mouse_stamina[0] = 0.7
        env.mouse_exhausted[0] = False
        env.cat_angle[0] = 0.3

        mouse_obs, cat_obs_before, critic = env.observations()
        self.assertEqual(mouse_obs.shape, (1, 8))
        self.assertEqual(cat_obs_before.shape, (1, 9))
        self.assertEqual(critic.shape, (1, 9))
        self.assertAlmostEqual(mouse_obs[0, 6], 0.7)

        expected = integrate_mouse(
            MouseState((0.0, 0.0), (0.2, 0.0), 0.7, False),
            MouseAction((0.0, 0.5)),
            game,
            game.dt,
        ).state
        env.step(np.array([[0.0, 0.5]]), np.zeros((1, 1)))
        np.testing.assert_allclose(env.mouse_velocity[0], expected.velocity)
        self.assertAlmostEqual(env.mouse_stamina[0], expected.stamina)
        self.assertEqual(env.mouse_exhausted[0], expected.exhausted)

        _, cat_obs_before_stamina_change, _ = env.observations()
        env.mouse_stamina[0] = 0.1
        _, cat_obs_after, _ = env.observations()
        np.testing.assert_array_equal(cat_obs_before_stamina_change, cat_obs_after)

    def test_one_stamina_enabled_training_iteration(self) -> None:
        training = SelfPlayConfig(
            device="cpu",
            num_envs=4,
            action_repeat=2,
            rollout_steps=4,
            iterations=1,
            ppo_epochs=1,
            minibatch_size=8,
            hidden_size=16,
            curriculum_iterations=1,
            checkpoint_interval=1,
            evaluation_episodes=1,
            training_horizon_min=0.2,
            training_horizon_max=0.2,
        )
        output = Path("outputs") / "test" / "stamina_self_play"
        trainer = SelfPlayTrainer(stamina_config(), training, output)
        rows = trainer.train()
        self.assertEqual(len(rows), 1)
        self.assertEqual(trainer.mouse.observation_size, 8)
        self.assertEqual(trainer.mouse.critic_state_size, 9)
        self.assertGreater(rows[0].completed_episodes, 0)
        self.assertTrue(np.isfinite(rows[0].mean_terminal_stamina))
        self.assertTrue(np.isfinite(rows[0].mean_acceleration_cost))
        self.assertTrue((output / "checkpoints" / "final.pt").exists())


if __name__ == "__main__":
    unittest.main()
