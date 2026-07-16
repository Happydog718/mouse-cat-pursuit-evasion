from __future__ import annotations

import math

import numpy as np

from mouse_cat.core.action import MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import (
    circular_distance,
    position_angle,
    signed_angular_difference,
)
from mouse_cat.observation.models import MouseObservation


def _unit_from_angle(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)


def _tracking_acceleration(
    desired_direction: np.ndarray,
    current_velocity: np.ndarray,
    max_speed: float,
    response_time: float,
) -> np.ndarray:
    norm = float(np.linalg.norm(desired_direction))
    if norm <= 1e-12:
        desired_velocity = np.zeros(2, dtype=np.float64)
    else:
        desired_velocity = desired_direction * (max_speed / norm)
    return (desired_velocity - current_velocity) / response_time


class RadialMousePolicy:
    """Accelerate outward along a fixed or initial radial direction."""

    def __init__(
        self,
        config: GameConfig,
        *,
        target_angle: float = math.pi,
        response_time: float = 0.15,
    ) -> None:
        self.config = config
        self.target_angle = target_angle
        self.response_time = response_time
        self._locked_angle = target_angle

    def reset(self, seed: int | None = None) -> None:
        self._locked_angle = self.target_angle

    def act(self, observation: MouseObservation) -> MouseAction:
        angle = position_angle(observation.self_state.position)
        if angle is not None and float(np.linalg.norm(observation.self_state.velocity)) > 1e-9:
            self._locked_angle = angle
        direction = _unit_from_angle(self._locked_angle)
        acceleration = _tracking_acceleration(
            direction,
            observation.self_state.velocity,
            self.config.mouse_max_speed,
            self.response_time,
        )
        return MouseAction(acceleration)


class OrbitDashMousePolicy:
    """Build angular separation near an orbit, then commit to shore."""

    def __init__(
        self,
        config: GameConfig,
        *,
        orbit_radius: float = 0.22,
        dash_separation: float = 2.7,
        response_time: float = 0.12,
    ) -> None:
        if not 0 < orbit_radius < config.radius:
            raise ValueError("orbit_radius must lie inside the pool")
        self.config = config
        self.orbit_radius = orbit_radius
        self.dash_separation = dash_separation
        self.response_time = response_time
        self._dashing = False
        self._dash_angle = math.pi

    def reset(self, seed: int | None = None) -> None:
        self._dashing = False
        self._dash_angle = math.pi

    def act(self, observation: MouseObservation) -> MouseAction:
        position = observation.self_state.position
        radius = float(np.linalg.norm(position))
        mouse_angle = position_angle(position)
        cat_angle = observation.observed_cat.angle

        if mouse_angle is None:
            # At the center, choose the point opposite the cat. No polar state
            # is assigned to the mouse itself.
            direction = _unit_from_angle(cat_angle + math.pi)
        elif self._dashing:
            direction = _unit_from_angle(self._dash_angle)
        else:
            separation = circular_distance(mouse_angle, cat_angle)
            if separation >= self.dash_separation and radius >= 0.75 * self.orbit_radius:
                self._dashing = True
                self._dash_angle = mouse_angle
                direction = _unit_from_angle(self._dash_angle)
            else:
                radial = _unit_from_angle(mouse_angle)
                error = signed_angular_difference(mouse_angle, cat_angle)
                turn_sign = 1.0 if error >= 0.0 else -1.0
                tangent = turn_sign * np.array([-radial[1], radial[0]])
                radial_correction = 2.5 * (self.orbit_radius - radius) * radial
                direction = tangent + radial_correction

        acceleration = _tracking_acceleration(
            direction,
            observation.self_state.velocity,
            self.config.mouse_max_speed,
            self.response_time,
        )
        return MouseAction(acceleration)

