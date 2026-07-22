from __future__ import annotations

import math

import numpy as np
import torch

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import clip_norm
from mouse_cat.core.state import CatMode
from mouse_cat.dynamics.burst import (
    MODE_TO_CODE,
    cat_mode_speed_multiplier,
    maximum_cat_angular_speed,
)
from mouse_cat.learning.models import ActorCritic
from mouse_cat.observation.models import CatObservation, MouseObservation


def _mouse_observation_vector(
    observation: MouseObservation, config: GameConfig
) -> np.ndarray:
    values = [
            observation.self_state.position[0] / config.radius,
            observation.self_state.position[1] / config.radius,
            observation.self_state.velocity[0] / config.mouse_max_speed,
            observation.self_state.velocity[1] / config.mouse_max_speed,
            math.sin(observation.observed_cat.angle),
            math.cos(observation.observed_cat.angle),
        ]
    if config.cat_burst.enabled:
        mode = MODE_TO_CODE[observation.observed_cat.mode]
        values.extend(float(index == mode) for index in range(4))
    return np.asarray(values, dtype=np.float32)


def _cat_observation_vector(
    observation: CatObservation, config: GameConfig
) -> np.ndarray:
    mouse = observation.observed_mouse
    cat = observation.self_state
    mouse_radius = float(np.linalg.norm(mouse.position))
    if mouse_radius <= 1e-10:
        relative_sin = 0.0
        relative_cos = 0.0
    else:
        mouse_bearing = math.atan2(float(mouse.position[1]), float(mouse.position[0]))
        relative = mouse_bearing - cat.angle
        relative_sin = math.sin(relative)
        relative_cos = math.cos(relative)
    values = [
            math.sin(cat.angle),
            math.cos(cat.angle),
            cat.angular_velocity / config.cat_max_angular_speed,
            relative_sin,
            relative_cos,
            mouse.position[0] / config.radius,
            mouse.position[1] / config.radius,
            mouse.velocity[0] / config.mouse_max_speed,
            mouse.velocity[1] / config.mouse_max_speed,
        ]
    if config.cat_burst.enabled:
        mode = MODE_TO_CODE[cat.mode]
        timer_scale = max(
            config.cat_burst.burst_duration,
            config.cat_burst.weak_duration,
            config.cat_burst.cooldown_duration,
        )
        values.extend(float(index == mode) for index in range(4))
        values.extend((cat.mode_time_remaining / timer_scale, float(cat.burst_available)))
    return np.asarray(values, dtype=np.float32)


class LearnedMousePolicy:
    def __init__(
        self,
        model: ActorCritic,
        config: GameConfig,
        *,
        device: str | torch.device = "cpu",
        action_repeat: int = 1,
    ) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.action_repeat = action_repeat
        self._remaining = 0
        self._last_action = MouseAction(np.zeros(2))

    def reset(self, seed: int | None = None) -> None:
        self._remaining = 0

    def act(self, observation: MouseObservation) -> MouseAction:
        if self._remaining > 0:
            self._remaining -= 1
            return self._last_action
        values = _mouse_observation_vector(observation, self.config)
        expected_size = 6 + (4 if self.config.cat_burst.enabled else 0)
        if self.config.mouse_stamina.enabled:
            values = np.append(
                values,
                (observation.self_state.stamina, observation.self_state.exhausted),
            ).astype(np.float32)
            expected_size += 2
        if self.model.observation_size == 7 and not self.config.cat_burst.enabled:
            # First-generation checkpoints observed the fixed deadline.
            remaining = np.clip(
                1.0 - observation.time / self.config.max_time, 0.0, 1.0
            )
            values = np.append(values, remaining).astype(np.float32)
        elif self.model.observation_size != expected_size:
            raise ValueError(
                f"unsupported mouse observation size {self.model.observation_size}"
            )
        vector = torch.as_tensor(
            values,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            normalized = torch.tanh(self.model.actor(vector))[0].cpu().numpy()
        normalized, _ = clip_norm(normalized, 1.0)
        self._last_action = MouseAction(
            normalized * self.config.mouse_max_acceleration
        )
        self._remaining = self.action_repeat - 1
        return self._last_action


class LearnedCatPolicy:
    def __init__(
        self,
        model: ActorCritic,
        config: GameConfig,
        *,
        device: str | torch.device = "cpu",
        action_repeat: int = 1,
    ) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.action_repeat = action_repeat
        self._remaining = 0
        self._last_action = CatAction(0.0)

    def reset(self, seed: int | None = None) -> None:
        self._remaining = 0

    def act(self, observation: CatObservation) -> CatAction:
        if self._remaining > 0:
            self._remaining -= 1
            return CatAction(self._last_action.angular_velocity, False)
        values = _cat_observation_vector(observation, self.config)
        expected_size = 15 if self.config.cat_burst.enabled else 9
        if self.model.observation_size == 10 and not self.config.cat_burst.enabled:
            remaining = np.clip(
                1.0 - observation.time / self.config.max_time, 0.0, 1.0
            )
            values = np.append(values, remaining).astype(np.float32)
        elif self.model.observation_size == 8 and not self.config.cat_burst.enabled:
            # Backward compatibility for checkpoints created before relative
            # bearing features were added; those also observed the deadline.
            values = np.delete(values, (3, 4))
            remaining = np.clip(
                1.0 - observation.time / self.config.max_time, 0.0, 1.0
            )
            values = np.append(values, remaining).astype(np.float32)
        elif self.model.observation_size != expected_size:
            raise ValueError(
                f"unsupported cat observation size {self.model.observation_size}"
            )
        vector = torch.as_tensor(
            values,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            normalized = torch.tanh(self.model.actor(vector))[0, 0].item()
            activate = False
            if self.model.binary_actor is not None:
                logit = self.model.binary_actor(vector)[0, 0].item()
                activate = (
                    observation.self_state.mode is CatMode.NORMAL
                    and observation.self_state.burst_available
                    and logit >= 0.0
                )
        command_mode = (
            MODE_TO_CODE[CatMode.BURST]
            if activate
            else MODE_TO_CODE[observation.self_state.mode]
        )
        multiplier = float(
            cat_mode_speed_multiplier(np.asarray(command_mode), self.config)
        )
        self._last_action = CatAction(
            normalized * self.config.cat_max_angular_speed * multiplier,
            activate,
        )
        self._remaining = self.action_repeat - 1
        return self._last_action
