from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import clip_norm
from mouse_cat.core.state import CatState, MouseState
from mouse_cat.dynamics.burst import CODE_TO_MODE, MODE_TO_CODE, advance_cat_resources
from mouse_cat.dynamics.stamina import advance_mouse_resources


@dataclass(frozen=True, slots=True)
class MouseIntegration:
    state: MouseState
    acceleration: np.ndarray
    acceleration_clipped: bool
    velocity_clipped: bool
    passive_acceleration: np.ndarray
    speed_cost: float
    acceleration_cost: float
    turning_cost: float
    recovery: float


@dataclass(frozen=True, slots=True)
class CatIntegration:
    state: CatState
    angular_velocity: float
    angular_velocity_clipped: bool
    burst_activated: bool
    invalid_burst_request: bool
    mode_durations: tuple[float, float, float, float]


def integrate_mouse(
    state: MouseState,
    action: MouseAction,
    config: GameConfig,
    dt: float,
) -> MouseIntegration:
    """Advance mouse state with a semi-implicit Euler step."""

    acceleration, acceleration_clipped = clip_norm(
        action.acceleration, config.mouse_max_acceleration
    )
    resource_step = advance_mouse_resources(
        state.velocity,
        acceleration,
        np.asarray(state.stamina),
        np.asarray(state.exhausted),
        config,
        dt,
    )
    velocity = resource_step.velocity
    position = state.position + velocity * dt
    return MouseIntegration(
        state=MouseState(
            position=position,
            velocity=velocity,
            stamina=float(resource_step.stamina),
            exhausted=bool(resource_step.exhausted),
        ),
        acceleration=resource_step.active_acceleration,
        acceleration_clipped=acceleration_clipped,
        velocity_clipped=bool(resource_step.velocity_clipped),
        passive_acceleration=resource_step.passive_acceleration,
        speed_cost=float(resource_step.speed_cost),
        acceleration_cost=float(resource_step.acceleration_cost),
        turning_cost=float(resource_step.turning_cost),
        recovery=float(resource_step.recovery),
    )


def integrate_cat(
    state: CatState,
    action: CatAction,
    config: GameConfig,
    dt: float,
) -> CatIntegration:
    step = advance_cat_resources(
        np.asarray(state.angle),
        np.asarray(MODE_TO_CODE[state.mode]),
        np.asarray(state.mode_time_remaining),
        np.asarray(state.burst_available),
        np.asarray(action.angular_velocity),
        np.asarray(action.activate_burst),
        config,
        dt,
    )
    mode = CODE_TO_MODE[int(step.mode)]
    return CatIntegration(
        state=CatState(
            angle=float(step.angle),
            angular_velocity=float(step.angular_velocity),
            mode=mode,
            mode_time_remaining=float(step.mode_time_remaining),
            burst_available=bool(step.burst_available),
        ),
        angular_velocity=float(step.angular_velocity),
        angular_velocity_clipped=bool(step.angular_velocity_clipped),
        burst_activated=bool(step.burst_activated),
        invalid_burst_request=bool(step.invalid_burst_request),
        mode_durations=tuple(float(value) for value in step.mode_durations),
    )
