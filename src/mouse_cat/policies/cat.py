from __future__ import annotations

import math

import numpy as np

from mouse_cat.core.action import CatAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import position_angle, signed_angular_difference
from mouse_cat.observation.models import CatObservation


def _boundary_intercept_angle(position: np.ndarray, velocity: np.ndarray, radius: float) -> float | None:
    speed_sq = float(np.dot(velocity, velocity))
    if speed_sq <= 1e-12:
        return position_angle(position)
    b = 2.0 * float(np.dot(position, velocity))
    c = float(np.dot(position, position)) - radius * radius
    discriminant = b * b - 4.0 * speed_sq * c
    if discriminant < 0.0:
        return position_angle(position)
    root = math.sqrt(discriminant)
    times = [
        value
        for value in ((-b - root) / (2.0 * speed_sq), (-b + root) / (2.0 * speed_sq))
        if value >= 0.0
    ]
    if not times:
        return position_angle(position)
    point = position + min(times) * velocity
    return position_angle(point)


class AngleFollowCatPolicy:
    """Follow the mouse's current polar angle; hold at the exact center."""

    def __init__(self, config: GameConfig, *, gain: float = 4.0) -> None:
        self.config = config
        self.gain = gain

    def reset(self, seed: int | None = None) -> None:
        return None

    def act(self, observation: CatObservation) -> CatAction:
        target = position_angle(observation.observed_mouse.position)
        if target is None:
            return CatAction(angular_velocity=0.0)
        error = signed_angular_difference(target, observation.self_state.angle)
        command = np.clip(
            self.gain * error,
            -self.config.cat_max_angular_speed,
            self.config.cat_max_angular_speed,
        )
        return CatAction(angular_velocity=float(command))


class InterceptCatPolicy:
    """Track the shore intersection of the mouse's current velocity ray."""

    def __init__(self, config: GameConfig, *, gain: float = 4.0) -> None:
        self.config = config
        self.gain = gain

    def reset(self, seed: int | None = None) -> None:
        return None

    def act(self, observation: CatObservation) -> CatAction:
        mouse = observation.observed_mouse
        target = _boundary_intercept_angle(
            mouse.position, mouse.velocity, self.config.radius
        )
        if target is None:
            return CatAction(angular_velocity=0.0)
        error = signed_angular_difference(target, observation.self_state.angle)
        command = np.clip(
            self.gain * error,
            -self.config.cat_max_angular_speed,
            self.config.cat_max_angular_speed,
        )
        return CatAction(angular_velocity=float(command))

