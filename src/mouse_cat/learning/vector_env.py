from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import TAU
from mouse_cat.core.state import CatMode
from mouse_cat.dynamics.burst import (
    MODE_TO_CODE,
    advance_cat_resources,
    cat_mode_speed_multiplier,
    maximum_cat_angular_speed,
)
from mouse_cat.dynamics.stamina import advance_mouse_resources
from mouse_cat.learning.config import SelfPlayConfig


MOUSE_ESCAPED = 1
MOUSE_CAPTURED = 2
HORIZON_BLOCKED = 3
# Backward-compatible name for external imports from the first learning build.
TIME_LIMIT = HORIZON_BLOCKED


def _wrap_angles(values: np.ndarray) -> np.ndarray:
    return (values + math.pi) % TAU - math.pi


def _clip_vector_norm(values: np.ndarray, maximum: float) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    scales = np.minimum(1.0, maximum / np.maximum(norms, 1e-12))
    return values * scales


def safe_exit_potential(
    mouse_position: np.ndarray,
    cat_angle: np.ndarray,
    game: GameConfig,
    samples: int,
) -> np.ndarray:
    """Return a bounded best-shore time margin without using mouse polar angle."""
    shore_angles = np.linspace(-math.pi, math.pi, samples, endpoint=False)
    shore = game.radius * np.stack(
        (np.cos(shore_angles), np.sin(shore_angles)), axis=1
    )
    mouse_distance = np.linalg.norm(
        shore[None, :, :] - mouse_position[:, None, :], axis=2
    )
    mouse_time = mouse_distance / game.mouse_max_speed
    cat_distance = np.abs(_wrap_angles(shore_angles[None, :] - cat_angle[:, None]))
    cat_time = np.maximum(cat_distance - game.capture_angle, 0.0)
    cat_time /= game.cat_max_angular_speed
    best_margin = np.max(cat_time - mouse_time, axis=1)
    crossing_time = game.radius / game.mouse_max_speed
    return np.tanh(best_margin / crossing_time)


@dataclass(frozen=True, slots=True)
class CompletedEpisode:
    winner: str
    reason: int
    terminal_time: float
    decision_steps: int
    shaped_mouse_return: float
    shaped_cat_return: float
    terminal_stamina: float
    minimum_stamina: float
    exhausted_fraction: float
    exhaustion_count: int
    speed_cost: float
    acceleration_cost: float
    turning_cost: float
    recovery: float
    burst_used: bool
    burst_activation_time: float
    invalid_burst_requests: int
    cat_mode_fractions: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class VectorStep:
    mouse_observation: np.ndarray
    cat_observation: np.ndarray
    critic_state: np.ndarray
    mouse_reward: np.ndarray
    cat_reward: np.ndarray
    done: np.ndarray
    completed: tuple[CompletedEpisode, ...]


class VectorMouseCatEnv:
    """NumPy-vectorized training environment matching the M1 physics rules."""

    def __init__(self, game: GameConfig, training: SelfPlayConfig) -> None:
        self.game = game
        self.training = training
        self.num_envs = training.num_envs
        self.mouse_observation_size = 6
        self.cat_observation_size = 9
        self.critic_state_size = 7
        if game.cat_burst.enabled:
            self.mouse_observation_size += 4
            self.cat_observation_size += 6
            self.critic_state_size += 6
        if game.mouse_stamina.enabled:
            self.mouse_observation_size += 2
            self.critic_state_size += 2
        self.cat_action_size = 2 if game.cat_burst.enabled else 1
        self.rng = np.random.default_rng(training.seed)
        self.mouse_position = np.zeros((self.num_envs, 2), dtype=np.float64)
        self.mouse_velocity = np.zeros((self.num_envs, 2), dtype=np.float64)
        self.mouse_stamina = np.ones(self.num_envs, dtype=np.float64)
        self.mouse_exhausted = np.zeros(self.num_envs, dtype=bool)
        self.cat_angle = np.zeros(self.num_envs, dtype=np.float64)
        self.cat_angular_velocity = np.zeros(self.num_envs, dtype=np.float64)
        self.cat_mode = np.zeros(self.num_envs, dtype=np.int8)
        self.cat_mode_time_remaining = np.zeros(self.num_envs, dtype=np.float64)
        self.cat_burst_available = np.zeros(self.num_envs, dtype=bool)
        self.time = np.zeros(self.num_envs, dtype=np.float64)
        self.horizon = np.zeros(self.num_envs, dtype=np.float64)
        self.decision_steps = np.zeros(self.num_envs, dtype=np.int32)
        self.episode_mouse_return = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_cat_return = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_minimum_stamina = np.ones(self.num_envs, dtype=np.float64)
        self.episode_exhausted_time = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_exhaustion_count = np.zeros(self.num_envs, dtype=np.int32)
        self.episode_speed_cost = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_acceleration_cost = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_turning_cost = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_recovery = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_burst_used = np.zeros(self.num_envs, dtype=bool)
        self.episode_burst_activation_time = np.full(
            self.num_envs, np.nan, dtype=np.float64
        )
        self.episode_invalid_burst_requests = np.zeros(
            self.num_envs, dtype=np.int32
        )
        self.episode_cat_mode_time = np.zeros((self.num_envs, 4), dtype=np.float64)
        self.radius_min = training.start_radius_min
        self.radius_max = training.start_radius_max
        self.relative_angle_max = training.start_relative_angle_max
        self.shaping_multiplier = 1.0
        self.reset()

    def set_curriculum(self, progress: float) -> None:
        value = min(max(float(progress), 0.0), 1.0)
        self.radius_min = (
            (1.0 - value) * self.training.start_radius_min
            + value * self.training.final_radius_min
        )
        self.radius_max = (
            (1.0 - value) * self.training.start_radius_max
            + value * self.training.final_radius_max
        )
        self.relative_angle_max = (
            (1.0 - value) * self.training.start_relative_angle_max
            + value * self.training.final_relative_angle_max
        )
        # Auxiliary rewards teach basic controllability early and disappear
        # entirely before final-policy training/evaluation.
        self.shaping_multiplier = 1.0 - value

    def reset(self, indices: np.ndarray | None = None) -> None:
        if indices is None:
            indices = np.arange(self.num_envs)
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            return
        # Uniform-in-area sampling avoids overrepresenting the center.
        squared_radius = self.rng.uniform(
            self.radius_min**2, self.radius_max**2, size=indices.size
        )
        radius = np.sqrt(squared_radius) * self.game.radius
        angle = self.rng.uniform(-math.pi, math.pi, size=indices.size)
        self.mouse_position[indices, 0] = radius * np.cos(angle)
        self.mouse_position[indices, 1] = radius * np.sin(angle)
        self.mouse_velocity[indices] = 0.0
        self.mouse_stamina[indices] = self.game.mouse_stamina.initial_stamina
        self.mouse_exhausted[indices] = (
            self.game.mouse_stamina.enabled
            and self.game.mouse_stamina.initial_stamina <= 0.0
        )
        relative_angle = self.rng.uniform(
            -self.relative_angle_max, self.relative_angle_max, size=indices.size
        )
        self.cat_angle[indices] = _wrap_angles(angle + relative_angle)
        self.cat_angular_velocity[indices] = 0.0
        self.cat_mode[indices] = MODE_TO_CODE[CatMode.NORMAL]
        self.cat_mode_time_remaining[indices] = 0.0
        self.cat_burst_available[indices] = self.game.cat_burst.enabled
        self.time[indices] = 0.0
        self.horizon[indices] = self.rng.uniform(
            self.training.training_horizon_min,
            self.training.training_horizon_max,
            size=indices.size,
        )
        self.decision_steps[indices] = 0
        self.episode_mouse_return[indices] = 0.0
        self.episode_cat_return[indices] = 0.0
        self.episode_minimum_stamina[indices] = self.mouse_stamina[indices]
        self.episode_exhausted_time[indices] = 0.0
        self.episode_exhaustion_count[indices] = 0
        self.episode_speed_cost[indices] = 0.0
        self.episode_acceleration_cost[indices] = 0.0
        self.episode_turning_cost[indices] = 0.0
        self.episode_recovery[indices] = 0.0
        self.episode_burst_used[indices] = False
        self.episode_burst_activation_time[indices] = np.nan
        self.episode_invalid_burst_requests[indices] = 0
        self.episode_cat_mode_time[indices] = 0.0

    def cat_action_mask(self) -> np.ndarray:
        """Return whether the Bernoulli burst action is meaningful per environment."""
        if not self.game.cat_burst.enabled:
            return np.zeros((self.num_envs, 0), dtype=bool)
        valid = self.cat_burst_available & (
            self.cat_mode == MODE_TO_CODE[CatMode.NORMAL]
        )
        return valid[:, None]

    def observations(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        radius = self.game.radius
        mouse_position = self.mouse_position / radius
        mouse_velocity = self.mouse_velocity / self.game.mouse_max_speed
        cat_sin = np.sin(self.cat_angle)[:, None]
        cat_cos = np.cos(self.cat_angle)[:, None]
        cat_omega = (
            self.cat_angular_velocity / maximum_cat_angular_speed(self.game)
        )[:, None]
        mouse_radius = np.linalg.norm(self.mouse_position, axis=1)
        mouse_bearing = np.arctan2(
            self.mouse_position[:, 1], self.mouse_position[:, 0]
        )
        relative_bearing = _wrap_angles(mouse_bearing - self.cat_angle)
        relative_sin = np.sin(relative_bearing)[:, None]
        relative_cos = np.cos(relative_bearing)[:, None]
        center = mouse_radius <= 1e-10
        relative_sin[center] = 0.0
        relative_cos[center] = 0.0

        mouse_parts = [mouse_position, mouse_velocity, cat_sin, cat_cos]
        critic_parts = [
            mouse_position,
            mouse_velocity,
            cat_sin,
            cat_cos,
            cat_omega,
        ]
        cat_resource_parts: list[np.ndarray] = []
        if self.game.cat_burst.enabled:
            mode_one_hot = np.eye(4, dtype=np.float64)[self.cat_mode]
            timer_scale = max(
                self.game.cat_burst.burst_duration,
                self.game.cat_burst.weak_duration,
                self.game.cat_burst.cooldown_duration,
            )
            private_resource = np.concatenate(
                (
                    mode_one_hot,
                    (self.cat_mode_time_remaining / timer_scale)[:, None],
                    self.cat_burst_available[:, None].astype(np.float64),
                ),
                axis=1,
            )
            mouse_parts.append(mode_one_hot)
            critic_parts.append(private_resource)
            cat_resource_parts.append(private_resource)
        if self.game.mouse_stamina.enabled:
            resource_state = np.stack(
                (self.mouse_stamina, self.mouse_exhausted.astype(np.float64)),
                axis=1,
            )
            mouse_parts.append(resource_state)
            critic_parts.append(resource_state)
        mouse_observation = np.concatenate(mouse_parts, axis=1).astype(np.float32)
        cat_observation = np.concatenate(
            (
                cat_sin,
                cat_cos,
                cat_omega,
                relative_sin,
                relative_cos,
                mouse_position,
                mouse_velocity,
                *cat_resource_parts,
            ),
            axis=1,
        ).astype(np.float32)
        critic_state = np.concatenate(critic_parts, axis=1).astype(np.float32)
        return mouse_observation, cat_observation, critic_state

    def step(self, mouse_action: np.ndarray, cat_action: np.ndarray) -> VectorStep:
        mouse_action = np.asarray(mouse_action, dtype=np.float64)
        cat_action = np.asarray(cat_action, dtype=np.float64)
        if mouse_action.shape != (self.num_envs, 2):
            raise ValueError(f"mouse action must have shape {(self.num_envs, 2)}")
        expected_cat_shape = (self.num_envs, self.cat_action_size)
        if not self.game.cat_burst.enabled and cat_action.shape == (self.num_envs,):
            cat_action = cat_action[:, None]
        if cat_action.shape != expected_cat_shape:
            raise ValueError(f"cat action must have shape {expected_cat_shape}")
        normalized_mouse = _clip_vector_norm(np.clip(mouse_action, -1.0, 1.0), 1.0)
        acceleration = normalized_mouse * self.game.mouse_max_acceleration
        activate_burst = (
            cat_action[:, 1] >= 0.5
            if self.game.cat_burst.enabled
            else np.zeros(self.num_envs, dtype=bool)
        )
        command_mode = self.cat_mode.copy()
        valid_activation = (
            activate_burst
            & self.cat_burst_available
            & (self.cat_mode == MODE_TO_CODE[CatMode.NORMAL])
        )
        command_mode[valid_activation] = MODE_TO_CODE[CatMode.BURST]
        requested_angular_velocity = (
            np.clip(cat_action[:, 0], -1.0, 1.0)
            * self.game.cat_max_angular_speed
            * cat_mode_speed_multiplier(command_mode, self.game)
        )

        radius_before = np.linalg.norm(self.mouse_position, axis=1)
        mouse_angle_before = np.arctan2(
            self.mouse_position[:, 1], self.mouse_position[:, 0]
        )
        separation_before = np.abs(
            _wrap_angles(self.cat_angle - mouse_angle_before)
        )
        safe_potential_before = None
        if self.training.safe_exit_reward_scale > 0:
            safe_potential_before = safe_exit_potential(
                self.mouse_position,
                self.cat_angle,
                self.game,
                self.training.safe_exit_potential_samples,
            )
        mouse_reward = np.zeros(self.num_envs, dtype=np.float32)
        cat_reward = np.zeros(self.num_envs, dtype=np.float32)
        elapsed_time = np.zeros(self.num_envs, dtype=np.float64)
        done = np.zeros(self.num_envs, dtype=bool)
        reason = np.zeros(self.num_envs, dtype=np.int8)
        terminal_time = np.full(self.num_envs, np.nan, dtype=np.float64)
        active = np.ones(self.num_envs, dtype=bool)

        for repeat_index in range(self.training.action_repeat):
            if not np.any(active):
                break
            indices = np.flatnonzero(active)
            p0 = self.mouse_position[indices].copy()
            velocity0 = self.mouse_velocity[indices].copy()
            stamina0 = self.mouse_stamina[indices].copy()
            exhausted0 = self.mouse_exhausted[indices].copy()
            cat0 = self.cat_angle[indices].copy()
            cat_mode0 = self.cat_mode[indices].copy()
            cat_timer0 = self.cat_mode_time_remaining[indices].copy()
            cat_available0 = self.cat_burst_available[indices].copy()

            resource_step = advance_mouse_resources(
                velocity0,
                acceleration[indices],
                stamina0,
                exhausted0,
                self.game,
                self.game.dt,
            )
            effective_stamina = resource_step.stamina.copy()
            effective_exhausted = resource_step.exhausted.copy()
            effective_speed_cost = resource_step.speed_cost.copy()
            effective_acceleration_cost = resource_step.acceleration_cost.copy()
            effective_turning_cost = resource_step.turning_cost.copy()
            effective_recovery = resource_step.recovery.copy()
            effective_duration = np.full(indices.size, self.game.dt)
            velocity = resource_step.velocity
            p1 = p0 + velocity * self.game.dt
            cat_step = advance_cat_resources(
                cat0,
                cat_mode0,
                cat_timer0,
                cat_available0,
                requested_angular_velocity[indices],
                activate_burst[indices] if repeat_index == 0 else False,
                self.game,
                self.game.dt,
            )
            cat1 = cat_step.angle

            self.mouse_velocity[indices] = velocity
            self.mouse_stamina[indices] = resource_step.stamina
            self.mouse_exhausted[indices] = resource_step.exhausted
            self.mouse_position[indices] = p1
            self.cat_angle[indices] = cat1
            self.cat_angular_velocity[indices] = cat_step.angular_velocity
            self.cat_mode[indices] = cat_step.mode
            self.cat_mode_time_remaining[indices] = cat_step.mode_time_remaining
            self.cat_burst_available[indices] = cat_step.burst_available
            newly_activated = cat_step.burst_activated & ~self.episode_burst_used[indices]
            if np.any(newly_activated):
                activated_indices = indices[newly_activated]
                self.episode_burst_used[activated_indices] = True
                self.episode_burst_activation_time[activated_indices] = self.time[
                    activated_indices
                ]
            self.episode_invalid_burst_requests[indices] += (
                cat_step.invalid_burst_request.astype(np.int32)
            )
            effective_cat_mode_durations = cat_step.mode_durations.copy()

            crossed_local = np.linalg.norm(p1, axis=1) >= self.game.radius
            if np.any(crossed_local):
                crossed_indices = indices[crossed_local]
                start = p0[crossed_local]
                end = p1[crossed_local]
                direction = end - start
                quadratic_a = np.sum(direction * direction, axis=1)
                quadratic_b = 2.0 * np.sum(start * direction, axis=1)
                quadratic_c = np.sum(start * start, axis=1) - self.game.radius**2
                discriminant = np.maximum(
                    quadratic_b**2 - 4.0 * quadratic_a * quadratic_c, 0.0
                )
                fraction = (-quadratic_b + np.sqrt(discriminant)) / np.maximum(
                    2.0 * quadratic_a, 1e-15
                )
                fraction = np.clip(fraction, 0.0, 1.0)
                contact = start + fraction[:, None] * direction
                contact *= self.game.radius / np.maximum(
                    np.linalg.norm(contact, axis=1, keepdims=True), 1e-15
                )
                contact_cat_step = advance_cat_resources(
                    cat0[crossed_local],
                    cat_mode0[crossed_local],
                    cat_timer0[crossed_local],
                    cat_available0[crossed_local],
                    requested_angular_velocity[crossed_indices],
                    (
                        activate_burst[crossed_indices]
                        if repeat_index == 0
                        else False
                    ),
                    self.game,
                    self.game.dt * fraction,
                )
                contact_cat = contact_cat_step.angle
                shore_angle = np.arctan2(contact[:, 1], contact[:, 0])
                separation = np.abs(_wrap_angles(contact_cat - shore_angle))
                captured = separation <= self.game.capture_angle + 1e-12

                contact_resource = advance_mouse_resources(
                    velocity0[crossed_local],
                    acceleration[crossed_indices],
                    stamina0[crossed_local],
                    exhausted0[crossed_local],
                    self.game,
                    self.game.dt * fraction,
                )
                effective_stamina[crossed_local] = contact_resource.stamina
                effective_exhausted[crossed_local] = contact_resource.exhausted
                effective_speed_cost[crossed_local] = contact_resource.speed_cost
                effective_acceleration_cost[crossed_local] = (
                    contact_resource.acceleration_cost
                )
                effective_turning_cost[crossed_local] = contact_resource.turning_cost
                effective_recovery[crossed_local] = contact_resource.recovery
                effective_duration[crossed_local] = self.game.dt * fraction

                self.mouse_position[crossed_indices] = contact
                self.mouse_velocity[crossed_indices] = contact_resource.velocity
                self.mouse_stamina[crossed_indices] = contact_resource.stamina
                self.mouse_exhausted[crossed_indices] = contact_resource.exhausted
                self.cat_angle[crossed_indices] = contact_cat
                self.cat_angular_velocity[crossed_indices] = (
                    contact_cat_step.angular_velocity
                )
                self.cat_mode[crossed_indices] = contact_cat_step.mode
                self.cat_mode_time_remaining[crossed_indices] = (
                    contact_cat_step.mode_time_remaining
                )
                self.cat_burst_available[crossed_indices] = (
                    contact_cat_step.burst_available
                )
                effective_cat_mode_durations[crossed_local] = (
                    contact_cat_step.mode_durations
                )
                done[crossed_indices] = True
                reason[crossed_indices] = np.where(
                    captured, MOUSE_CAPTURED, MOUSE_ESCAPED
                )
                mouse_reward[crossed_indices] = np.where(
                    captured,
                    -self.training.mouse_capture_penalty,
                    self.training.mouse_escape_reward,
                )
                cat_reward[crossed_indices] = np.where(
                    captured,
                    self.training.cat_capture_reward,
                    -self.training.cat_escape_penalty,
                )
                elapsed_time[crossed_indices] += self.game.dt * fraction
                terminal_time[crossed_indices] = (
                    self.time[crossed_indices] + self.game.dt * fraction
                )
                active[crossed_indices] = False

            self.episode_minimum_stamina[indices] = np.minimum(
                self.episode_minimum_stamina[indices], effective_stamina
            )
            self.episode_exhausted_time[indices] += (
                exhausted0.astype(np.float64) * effective_duration
            )
            self.episode_exhaustion_count[indices] += (
                ~exhausted0 & effective_exhausted
            ).astype(np.int32)
            self.episode_speed_cost[indices] += effective_speed_cost
            self.episode_acceleration_cost[indices] += effective_acceleration_cost
            self.episode_turning_cost[indices] += effective_turning_cost
            self.episode_recovery[indices] += effective_recovery
            self.episode_cat_mode_time[indices] += effective_cat_mode_durations

            surviving = indices[~crossed_local]
            if surviving.size:
                elapsed_time[surviving] += self.game.dt
                self.time[surviving] += self.game.dt
                timed_out = self.time[surviving] >= self.horizon[surviving] - 1e-12
                if np.any(timed_out):
                    timeout_indices = surviving[timed_out]
                    done[timeout_indices] = True
                    reason[timeout_indices] = HORIZON_BLOCKED
                    mouse_reward[timeout_indices] = -self.training.mouse_block_penalty
                    cat_reward[timeout_indices] = self.training.cat_block_reward
                    terminal_time[timeout_indices] = self.time[timeout_indices]
                    active[timeout_indices] = False

        mouse_reward -= (
            self.training.mouse_time_cost_rate * elapsed_time
        ).astype(np.float32)
        self.decision_steps += 1
        nonterminal = ~done
        mouse_shaping = np.zeros(self.num_envs, dtype=np.float32)
        cat_shaping = np.zeros(self.num_envs, dtype=np.float32)
        if safe_potential_before is not None:
            safe_potential_after = np.zeros(self.num_envs, dtype=np.float64)
            if np.any(nonterminal):
                safe_potential_after[nonterminal] = safe_exit_potential(
                    self.mouse_position[nonterminal],
                    self.cat_angle[nonterminal],
                    self.game,
                    self.training.safe_exit_potential_samples,
                )
            safe_reward = self.training.safe_exit_reward_scale * (
                self.training.gamma * safe_potential_after - safe_potential_before
            )
            mouse_shaping += safe_reward.astype(np.float32)
        if (
            self.training.progress_reward_scale > 0
            and self.shaping_multiplier > 0
            and np.any(nonterminal)
        ):
            radius_after = np.linalg.norm(self.mouse_position[nonterminal], axis=1)
            progress = (radius_after - radius_before[nonterminal]) / self.game.radius
            progress_reward = (
                self.shaping_multiplier
                * self.training.progress_reward_scale
                * progress
            ).astype(np.float32)
            mouse_shaping[nonterminal] += progress_reward
            cat_shaping[nonterminal] -= progress_reward
        if (
            self.training.cat_tracking_reward_scale > 0
            and self.shaping_multiplier > 0
            and np.any(nonterminal)
        ):
            mouse_angle_after = np.arctan2(
                self.mouse_position[nonterminal, 1],
                self.mouse_position[nonterminal, 0],
            )
            separation_after = np.abs(
                _wrap_angles(
                    self.cat_angle[nonterminal] - mouse_angle_after
                )
            )
            tracking_progress = (
                separation_before[nonterminal] - separation_after
            ) / math.pi
            tracking_reward = (
                self.shaping_multiplier
                * self.training.cat_tracking_reward_scale
                * tracking_progress
            ).astype(np.float32)
            cat_shaping[nonterminal] += tracking_reward
            mouse_shaping[nonterminal] -= tracking_reward
        # Early auxiliary shaping remains competitive and anneals to zero.
        # Terminal rewards and the mouse waiting cost are intentionally not
        # mirrored because this version is a general-sum game.
        mouse_reward += mouse_shaping
        cat_reward += cat_shaping
        self.episode_mouse_return += mouse_reward
        self.episode_cat_return += cat_reward

        completed: list[CompletedEpisode] = []
        for index in np.flatnonzero(done):
            completed.append(
                CompletedEpisode(
                    winner=(
                        "mouse"
                        if reason[index] == MOUSE_ESCAPED
                        else "cat"
                        if reason[index] == MOUSE_CAPTURED
                        else "none"
                    ),
                    reason=int(reason[index]),
                    terminal_time=float(terminal_time[index]),
                    decision_steps=int(self.decision_steps[index]),
                    shaped_mouse_return=float(self.episode_mouse_return[index]),
                    shaped_cat_return=float(self.episode_cat_return[index]),
                    terminal_stamina=float(self.mouse_stamina[index]),
                    minimum_stamina=float(self.episode_minimum_stamina[index]),
                    exhausted_fraction=float(
                        self.episode_exhausted_time[index]
                        / max(terminal_time[index], 1e-12)
                    ),
                    exhaustion_count=int(self.episode_exhaustion_count[index]),
                    speed_cost=float(self.episode_speed_cost[index]),
                    acceleration_cost=float(self.episode_acceleration_cost[index]),
                    turning_cost=float(self.episode_turning_cost[index]),
                    recovery=float(self.episode_recovery[index]),
                    burst_used=bool(self.episode_burst_used[index]),
                    burst_activation_time=float(
                        self.episode_burst_activation_time[index]
                    ),
                    invalid_burst_requests=int(
                        self.episode_invalid_burst_requests[index]
                    ),
                    cat_mode_fractions=tuple(
                        float(value / max(terminal_time[index], 1e-12))
                        for value in self.episode_cat_mode_time[index]
                    ),
                )
            )

        self.reset(np.flatnonzero(done))
        mouse_observation, cat_observation, critic_state = self.observations()
        return VectorStep(
            mouse_observation=mouse_observation,
            cat_observation=cat_observation,
            critic_state=critic_state,
            mouse_reward=mouse_reward,
            cat_reward=cat_reward,
            done=done,
            completed=tuple(completed),
        )
