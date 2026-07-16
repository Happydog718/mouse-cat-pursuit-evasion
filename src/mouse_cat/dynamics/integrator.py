from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import clip_norm, wrap_angle
from mouse_cat.core.state import CatState, MouseState


@dataclass(frozen=True, slots=True)
class MouseIntegration:
    state: MouseState
    acceleration: np.ndarray
    acceleration_clipped: bool
    velocity_clipped: bool


@dataclass(frozen=True, slots=True)
class CatIntegration:
    state: CatState
    angular_velocity: float
    angular_velocity_clipped: bool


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
    proposed_velocity = state.velocity + acceleration * dt
    velocity, velocity_clipped = clip_norm(proposed_velocity, config.mouse_max_speed)
    position = state.position + velocity * dt
    return MouseIntegration(
        state=MouseState(position=position, velocity=velocity, stamina=state.stamina),
        acceleration=acceleration,
        acceleration_clipped=acceleration_clipped,
        velocity_clipped=velocity_clipped,
    )


def integrate_cat(
    state: CatState,
    action: CatAction,
    config: GameConfig,
    dt: float,
) -> CatIntegration:
    requested = float(action.angular_velocity)
    maximum = config.cat_max_angular_speed
    angular_velocity = min(max(requested, -maximum), maximum)
    clipped = angular_velocity != requested
    angle = wrap_angle(state.angle + angular_velocity * dt)
    return CatIntegration(
        state=CatState(
            angle=angle,
            angular_velocity=angular_velocity,
            mode=state.mode,
            mode_time_remaining=state.mode_time_remaining,
            burst_available=state.burst_available,
        ),
        angular_velocity=angular_velocity,
        angular_velocity_clipped=clipped,
    )

