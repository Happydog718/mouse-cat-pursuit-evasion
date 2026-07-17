from __future__ import annotations

import math

import numpy as np
import torch

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import clip_norm
from mouse_cat.learning.models import ActorCritic
from mouse_cat.observation.models import CatObservation, MouseObservation


def _mouse_observation_vector(
    observation: MouseObservation, config: GameConfig
) -> np.ndarray:
    return np.array(
        [
            observation.self_state.position[0] / config.radius,
            observation.self_state.position[1] / config.radius,
            observation.self_state.velocity[0] / config.mouse_max_speed,
            observation.self_state.velocity[1] / config.mouse_max_speed,
            math.sin(observation.observed_cat.angle),
            math.cos(observation.observed_cat.angle),
        ],
        dtype=np.float32,
    )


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
    return np.array(
        [
            math.sin(cat.angle),
            math.cos(cat.angle),
            cat.angular_velocity / config.cat_max_angular_speed,
            relative_sin,
            relative_cos,
            mouse.position[0] / config.radius,
            mouse.position[1] / config.radius,
            mouse.velocity[0] / config.mouse_max_speed,
            mouse.velocity[1] / config.mouse_max_speed,
        ],
        dtype=np.float32,
    )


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
        if self.model.observation_size == 8:
            values = np.append(
                values,
                (observation.self_state.stamina, observation.self_state.exhausted),
            ).astype(np.float32)
        elif self.model.observation_size == 7:
            # First-generation checkpoints observed the fixed deadline.
            remaining = np.clip(
                1.0 - observation.time / self.config.max_time, 0.0, 1.0
            )
            values = np.append(values, remaining).astype(np.float32)
        elif self.model.observation_size != 6:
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
            return self._last_action
        values = _cat_observation_vector(observation, self.config)
        if self.model.observation_size == 10:
            remaining = np.clip(
                1.0 - observation.time / self.config.max_time, 0.0, 1.0
            )
            values = np.append(values, remaining).astype(np.float32)
        elif self.model.observation_size == 8:
            # Backward compatibility for checkpoints created before relative
            # bearing features were added; those also observed the deadline.
            values = np.delete(values, (3, 4))
            remaining = np.clip(
                1.0 - observation.time / self.config.max_time, 0.0, 1.0
            )
            values = np.append(values, remaining).astype(np.float32)
        vector = torch.as_tensor(
            values,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            normalized = torch.tanh(self.model.actor(vector))[0, 0].item()
        self._last_action = CatAction(
            normalized * self.config.cat_max_angular_speed
        )
        self._remaining = self.action_repeat - 1
        return self._last_action
